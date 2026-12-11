"""flight_client/aux_heads.py -- the onboard out-of-frame fallback (DET_NET_AUX_ONBOARD).

    python3 -m pytest -q flight_client/test_aux_heads.py

numpy + cv2 only. The full-graph equivalence against amodal_server (torch) was tools/amodal_corners/onboard_equivalence.py (at
the tag archive/pq2-full-research); here: the PnP and camera are the net's own pose.py and camera.py (now tools/video/, beside the
renderer that draws through them) to the last bit, the decode finds what was planted, PnP is skipped only under pnp_min_score, and
the learned stage calls the source with the frame (and survives it failing).
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import aux_heads as ah  # noqa: E402
import gate_net as gn  # noqa: E402

AMODAL = os.path.join(REPO, "tools", "video")       # camera.py, pose.py, camera_gollum_1920.json: the amodal net's own
SPEC = dict(head="amodal_corners", canvas_wh=[640, 384], picture_wh=[640, 360], picture_y0=12, pad_value=114, stride=8,
            score_thr=0.25, max_det=8, temperature=2.0, accept_rel_sigma=0.0868)


def _tools():
    sys.path.insert(0, AMODAL)
    import camera as cam_mod
    import pose as pose_mod
    return cam_mod, pose_mod


def _spec():
    import json
    cam = json.load(open(os.path.join(AMODAL, "camera_gollum_1920.json")))
    return dict(SPEC, camera=dict(K=cam["K"], dist=cam["dist"]))


class _FakeBackend:
    path = "fake.onnx"
    input_shape = (1, 3, 384, 640)

    def __init__(self, out=None):
        self.out = out

    def run(self, x):
        self.x = x
        return self.out

    def describe(self):
        return dict(backend="fake")


def test_camera_and_pnp_are_tools_pose_bit_for_bit():
    cam_mod, pose_mod = _tools()
    ref = cam_mod.GateCamera.load()
    sp = _spec()
    cam = ah.GateCamera(sp["camera"]["K"], sp["camera"]["dist"], 640)
    assert cam.r_lim == ref.r_lim
    rng = np.random.default_rng(3)
    n_posed = 0
    for k in range(40):
        # a gate 1-7 m ahead, yawed, partly out of the picture (the amodal case), noisy corners
        t = np.array([rng.uniform(-1.5, 1.5), rng.uniform(-0.8, 0.8), rng.uniform(1.0, 7.0)])
        a = np.radians(rng.uniform(-50, 50))
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        X = (R @ pose_mod.MODEL.T).T + t
        uv, ok = ref.project(X)
        uv = uv + rng.normal(0, 0.7, uv.shape)
        use = ok & (rng.uniform(size=8) > 0.15)
        sig = rng.uniform(0.5, 4.0, 8)
        xy0, xy1 = ref.unproject(uv[ok]), cam.unproject(uv[ok])
        assert np.array_equal(xy0, xy1)
        r0 = pose_mod.solve(ref, uv, use, sig)
        r1 = ah.solve_pose(cam, uv, use, sig)
        assert (r0 is None) == (r1 is None)
        if r0 is None:
            continue
        n_posed += 1
        for key in ("R", "t", "cov_t"):
            assert np.array_equal(np.asarray(r0[key]), np.asarray(r1[key])), key
        assert r0["cov_n_deg"] == r1["cov_n_deg"] and r0["rms_norm"] == r1["rms_norm"]
    assert n_posed >= 30


@pytest.mark.skipif(ah._native_post() is None, reason="_gate_net_native with aux_post (native/build.sh gate_net)")
def test_the_cpp_canvas_and_pnp_are_the_numpy_ones():
    cam_mod, pose_mod = _tools()
    ref = cam_mod.GateCamera.load()
    sp = _spec()
    hn = ah.AmodalCorners(_FakeBackend(), sp, native=True)
    hp = ah.AmodalCorners(_FakeBackend(), sp, native=False)
    tap = np.random.default_rng(2).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    assert np.array_equal(hn.preprocess(tap), hp.preprocess(tap)), "the canvas: bit for bit"
    rng = np.random.default_rng(5)
    worst = dict(t=0.0, R=0.0, cov=0.0, n=0.0)
    n_posed = 0
    for k in range(200):
        t = np.array([rng.uniform(-2, 2), rng.uniform(-1, 1), rng.uniform(0.6, 9.0)])
        a, b = np.radians(rng.uniform(-60, 60)), np.radians(rng.uniform(-10, 10))
        Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
        uv, ok = ref.project(((Ry @ Rx) @ pose_mod.MODEL.T).T + t)
        uv = uv + rng.normal(0, 1.0, uv.shape)
        use = ok & (rng.uniform(size=8) > 0.2)
        sig = rng.uniform(0.3, 6.0, 8)
        r0, r1 = hp.solve(uv, use, sig), hn.solve(uv, use, sig)
        assert (r0 is None) == (r1 is None), k
        if r0 is None:
            continue
        n_posed += 1
        sc = np.linalg.norm(r0["t"])
        worst["t"] = max(worst["t"], float(np.abs(r0["t"] - r1["t"]).max() / sc))
        worst["R"] = max(worst["R"], float(np.abs(r0["R"] - r1["R"]).max()))
        worst["cov"] = max(worst["cov"], float(np.abs(r0["cov_t"] - r1["cov_t"]).max() / np.abs(r0["cov_t"]).max()))
        worst["n"] = max(worst["n"], abs(r0["cov_n_deg"] - r1["cov_n_deg"]) / max(r0["cov_n_deg"], 1e-9))
        assert r0["n"] == r1["n"]
    assert n_posed > 120
    # not bit-identical (LAPACK vs cv::solve / invert, BLAS sums): measured 1e-9 relative in t, 1e-7 in the covariance
    assert worst["t"] < 1e-7 and worst["R"] < 1e-6 and worst["cov"] < 1e-5 and worst["n"] < 1e-5, worst


def _heads(peaks):
    """Raw heads (1, ..., 48, 80) with heat logits planted: peaks = [(cy, cx, logit, flags (8,))]."""
    H, W = 48, 80
    out = dict(heat=np.full((1, 1, H, W), -9.0, np.float32), sub=np.zeros((1, 2, H, W), np.float32),
               logscale=np.full((1, H, W), np.log(40.0), np.float32), off=np.zeros((1, 8, 2, H, W), np.float32),
               logsig=np.full((1, 8, H, W), np.log(0.05), np.float32), flag=np.zeros((1, 8, 4, H, W), np.float32))
    unit = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-2, -2], [2, -2], [2, 2], [-2, 2]], np.float32) * 0.5
    for cy, cx, logit, flags in peaks:
        out["heat"][0, 0, cy, cx] = logit
        out["heat"][0, 0, cy, cx + 1] = logit - 0.5          # a neighbour: suppressed by the 3 x 3 max
        out["off"][0, :, :, cy, cx] = unit
        for i, f in enumerate(flags):
            out["flag"][0, i, f, cy, cx] = 5.0
    return out


def test_decode_takes_the_peaks_over_threshold_with_their_corners():
    head = ah.AmodalCorners(_FakeBackend(), _spec())
    out = _heads([(20, 30, 2.0, [2] * 8), (10, 60, 0.5, [0, 0, 2, 2, 2, 2, 3, 3]), (40, 5, -2.0, [2] * 8)])
    d = head.decode(out)
    assert len(d) == 2, "sigmoid(-2) = 0.12 < 0.25; the neighbours are not maxima"
    assert abs(d[0]["score"] - 1 / (1 + np.exp(-2.0))) < 1e-6 and abs(d[1]["score"] - 1 / (1 + np.exp(-0.5))) < 1e-6
    cxp, cyp = 30.5 * 8 - 0.5, 20.5 * 8 - 0.5 - 12
    np.testing.assert_allclose(d[0]["corners"][0], [cxp - 20, cyp - 20], atol=1e-4)
    np.testing.assert_allclose(d[0]["corners"][6], [cxp + 40, cyp + 40], atol=1e-4)
    np.testing.assert_allclose(d[0]["sigma_px"], 2.0, rtol=1e-5)
    assert d[1]["flag_prob"].argmax(1).tolist() == [0, 0, 2, 2, 2, 2, 3, 3]


def test_rows_pose_only_from_pnp_min_score_and_scale_to_the_tap():
    sp = _spec()
    cam_mod, pose_mod = _tools()
    ref = cam_mod.GateCamera.load()
    X = pose_mod.MODEL + np.array([0.2, 0.1, 3.0])
    uv, _ = ref.project(X)
    det = dict(score=0.9, corners=uv.astype(np.float32), sigma_px=np.full(8, 1.0, np.float32),
               flag_prob=np.tile([0, 0, 1.0, 0], (8, 1)))
    low = dict(det, score=0.4)
    head = ah.AmodalCorners(_FakeBackend(), sp, pnp_min_score=0.5)
    rows = head.rows([det, low], 960)
    assert rows[0]["t"] is not None and abs(rows[0]["range_m"] - np.linalg.norm([0.2, 0.1, 3.0])) < 0.05
    assert rows[0]["accepted"] and rows[0]["head"] == "amodal_corners"
    assert rows[1]["t"] is None and not rows[1]["accepted"] and np.isnan(rows[1]["range_m"]), "under pnp_min_score: unposed"
    np.testing.assert_allclose(rows[0]["uv8"], (uv.astype(np.float32).astype(float) + 0.5) * 1.5 - 0.5)
    assert ah.AmodalCorners(_FakeBackend(), sp, pnp_min_score=0.0).rows([low], 960)[0]["t"] is not None


def test_preprocess_is_the_servers_canvas():
    import cv2
    head = ah.AmodalCorners(_FakeBackend(), _spec())
    tap = np.random.default_rng(1).integers(0, 256, (540, 960, 3), dtype=np.uint8)
    x = head.preprocess(tap)
    small = cv2.resize(tap, (640, 360), interpolation=cv2.INTER_AREA)
    can = np.full((384, 640, 3), 114, np.uint8)
    can[12:372] = small
    assert x.dtype == np.float32 and x.shape == (1, 3, 384, 640)
    assert np.array_equal(x[0], can[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / np.float32(255.0))


def test_refusals():
    with pytest.raises(ah.AuxConfigError):
        ah.build_head("amodal_corners", "ort", None)
    with pytest.raises(ah.AuxConfigError):
        ah.build_head("amodal_corners", "ort", "/no/such/model.onnx")
    with pytest.raises(ah.AuxConfigError):
        ah.make_backend("tflite", "x")
    with pytest.raises(ah.AuxConfigError):
        ah.AmodalCorners(_FakeBackend(), dict(_spec(), head="close_pose"))
    fb = _FakeBackend()
    fb.input_shape = (1, 3, 576, 960)
    with pytest.raises(ah.AuxConfigError):
        ah.AmodalCorners(fb, _spec())
    c = gn.NetConfig()
    assert c.aux_onboard is False and c.aux_backend == "trt" and c.aux_model is None, "params.yaml: default OFF"


def test_the_stage_calls_the_onboard_source_with_the_frame(monkeypatch):
    seen = []

    class Src:
        last_ms = 1.5

        def __call__(self, img):
            seen.append(img.shape)
            return []

    monkeypatch.setattr(gn, "AUX_SOURCE", lambda: (_ for _ in ()).throw(AssertionError("onboard wins over AUX_SOURCE")))
    st = gn.LearnedStage.__new__(gn.LearnedStage)
    st.cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True)
    st.aux = Src()
    img = np.zeros((540, 960, 3), np.uint8)
    from types import SimpleNamespace as NS
    row = NS(method="v2+net+corners", area_px=10.0, range_trusted=False)
    assert st._aux(None, img, [row]) == [row] and seen == [(540, 960, 3)]
    assert st.aux_last == dict(ms=1.5, n=0)

    class Bad:
        def __call__(self, img):
            raise RuntimeError("cuda gone")
    st.aux = Bad()
    assert st._aux(None, img, [row]) == [row], "a failing head: no fallback this frame, never a crash"
    assert "cuda gone" in st.aux_last["error"]


def test_aux_source_concatenates_heads_and_renumbers():
    class H:
        def __init__(self, n, name):
            self.n, self.name = n, name

        def detect(self, img, lazy=False):
            return [dict(idx=0, head=self.name, uv8=np.zeros((8, 2))) for _ in range(self.n)]

        def describe(self):
            return dict(head=self.name)
    src = ah.AuxSource([H(2, "amodal_corners"), H(1, "close_pose")])
    rows = src(np.zeros((540, 960, 3), np.uint8))
    assert [r["idx"] for r in rows] == [0, 1, 2] and [r["head"] for r in rows] == ["amodal_corners"] * 2 + ["close_pose"]


def test_lazy_pnp_solves_in_pick_order_and_the_pick_is_unchanged():
    """Rows solved largest outer quad first until gate_net's rule passes: the stage's pick is the one it makes with every
    row solved; solve_all() completes the rest (the chain's pick)."""
    sp = _spec()
    cam_mod, pose_mod = _tools()
    ref = cam_mod.GateCamera.load()
    dets = []
    for z, sc in ((7.5, 0.9), (2.5, 0.8), (4.0, 0.95), (3.0, 0.3)):          # areas: z 2.5 > 3.0 > 4.0 > 7.5
        uv, _ = ref.project(pose_mod.MODEL + np.array([0.1, 0.0, z]))
        dets.append(dict(score=sc, corners=uv.astype(np.float32), sigma_px=np.full(8, 1.0, np.float32),
                         flag_prob=np.tile([0, 0, 1.0, 0], (8, 1))))
    head = ah.AmodalCorners(_FakeBackend(), sp, pnp_min_score=gn.AUX_MIN_SCORE)
    full = head.rows(dets, 960)
    cfg = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True)
    want = gn.aux_pose_pick(full, cfg.aux_rel_max, cfg.aux_pose_max_range_m, None, cfg.aux_pose_min_range_m)
    src = ah.AuxSource([head], gn.aux_first_ok(cfg))
    rows = src.resolve(ah.Rows(head.rows(dets, 960, lazy=True)))
    got = gn.aux_pose_pick(rows, cfg.aux_rel_max, cfg.aux_pose_max_range_m, None, cfg.aux_pose_min_range_m)
    assert want is not None and got["idx"] == want["idx"] == 1 and rows.n_pnp == 1, "the largest passes first: one PnP"
    assert rows[3].get("_solve") is None and rows[3]["t"] is None, "under AUX_MIN_SCORE: never solved"
    rows.solve_all()
    assert rows.n_pnp == 3 and all(np.array_equal(a["t"], b["t"]) for a, b in zip(rows[:3], full[:3]))
    # nothing passes the pose rule (range cap 1 m): every row solved on the way, the chain's pick unchanged
    cfg2 = gn.NetConfig(DET_NET_AUX_POSE_PUBLISH=True, DET_NET_AUX_POSE_MAX_RANGE_M=1.0)
    rows2 = ah.AuxSource([head], gn.aux_first_ok(cfg2)).resolve(ah.Rows(head.rows(dets, 960, lazy=True)))
    assert rows2.n_pnp == 3 and gn.aux_pick(rows2)["idx"] == gn.aux_pick(full)["idx"]


sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import localcfg  # noqa: E402

AUX_ONNX = localcfg.get("aux_onnx")      # this machine's exported head (local.yaml; the environment's AUX_ONNX until 2026-11-11)


@pytest.mark.skipif(not AUX_ONNX, reason="local.yaml aux_onnx: <exported .onnx with its .aux.json> to run the graph")
def test_the_graph_runs_on_onnxruntime():
    pytest.importorskip("onnxruntime")
    head = ah.build_head("amodal_corners", "ort", os.path.expanduser(AUX_ONNX), threads=2)
    rows = head.detect(np.full((540, 960, 3), 90, np.uint8))
    assert isinstance(rows, list) and set(head.last_ms) >= {"pre", "infer", "decode", "pnp", "total"}


GOLLUM_JSON = os.path.join(REPO, "calibration", "gollum", "camera_intrinsics.json")


def _project_tap(cam, X):
    """Model points in the camera frame -> picture px (640 wide) through a DroneCamera (cv2, its distortion)."""
    import cv2
    uv, _ = cv2.projectPoints(np.asarray(X, float), np.zeros(3), np.zeros(3), cam.K, cam.dist)
    return (uv.reshape(-1, 2) + 0.5) * (640.0 / cam.width) - 0.5


@pytest.mark.parametrize("native", [False, None])
def test_a_scaled_focal_length_scales_the_range(native):
    """The PnP solves with the head's camera: the same picture through fx, fy x 1.25 (no distortion, a fronto-parallel gate)
    is a gate 1.25x as far, straight ahead the same; the C++ and numpy solves agree on a non-1920 camera."""
    if native is None and ah._native_post() is None:
        pytest.skip("_gate_net_native with aux_post")
    K = np.array([[633.77, 0.0, 487.61], [0.0, 631.95, 257.12], [0.0, 0.0, 1.0]])
    base = ah.DroneCamera(K, np.zeros(5), 960, 540, "test")
    t_true = np.array([0.3, 0.1, 3.0])
    uv = _project_tap(base, ah.GATE_MODEL + t_true - [0, 0, ah.GATE_DEPTH_HALF_M])   # the face toward the camera
    use, sig = np.ones(8, bool), np.full(8, 1.0)
    K2 = K.copy()
    K2[0, 0] *= 1.25
    K2[1, 1] *= 1.25
    longer = ah.DroneCamera(K2, np.zeros(5), 960, 540, "test x1.25")
    r = [ah.AmodalCorners(_FakeBackend(), _spec(), native=native, camera=c).solve(uv, use, sig) for c in (base, longer)]
    np.testing.assert_allclose(r[0]["t"], t_true, atol=2e-3)
    assert abs(r[1]["t"][2] / r[0]["t"][2] - 1.25) < 0.01, (r[0]["t"], r[1]["t"])
    np.testing.assert_allclose(r[1]["t"][:2], r[0]["t"][:2], atol=5e-3)
    assert abs(np.linalg.norm(r[1]["t"]) / np.linalg.norm(r[0]["t"]) - 1.25) < 0.01


def test_the_drones_calibration_through_camera_model():
    """DroneCamera.from_json is camera_model's loader scaled as DET_CALIB_FRAME_W scales it; gollum's file at the 960 tap is
    the training camera (camera_gollum_1920.json, the same lens) to well under a pixel, so the poses agree."""
    cam_mod, pose_mod = _tools()
    ref = cam_mod.GateCamera.load()
    c = ah.DroneCamera.from_json(GOLLUM_JSON, 960)
    assert (c.width, c.height) == (960, 540) and c.source == GOLLUM_JSON
    import camera_model
    fx, fy, cx, cy = camera_model.load_calibration(GOLLUM_JSON)[:4]
    np.testing.assert_allclose(c.K, [[fx / 2, 0, cx / 2], [0, fy / 2, cy / 2], [0, 0, 1]])
    gd_like = type("GD", (), dict(CAMERA_MATRIX=c.K, DIST_COEFFS=c.dist.reshape(1, 5), IMG_W=960, IMG_H=540, CALIB_SOURCE="x"))
    assert np.array_equal(ah.DroneCamera.from_detector(gd_like).K, c.K)
    hs = ah.AmodalCorners(_FakeBackend(), _spec(), native=False)
    hd = ah.AmodalCorners(_FakeBackend(), _spec(), native=False, camera=c)
    assert hs.camera.width == 1920 and hd.camera is c
    uv, ok = ref.project(pose_mod.MODEL + np.array([0.6, -0.2, 2.5]))
    assert ok.all()
    r0, r1 = hs.solve(uv, ok, np.full(8, 1.0)), hd.solve(uv, ok, np.full(8, 1.0))
    assert np.abs(r0["t"] - r1["t"]).max() < 2e-3 * np.linalg.norm(r0["t"])
    with pytest.raises(ah.AuxConfigError):
        ah.DroneCamera(c.K, [0.1, 0, 0, 0, 0, 0.2, 0, 0], 960, 540, "rational")
    assert ah.DroneCamera(c.K, [[0.1, 0, 0, 0, 0, 0, 0, 0]], 960, 540).dist.shape == (5,)


def test_build_head_hands_every_head_the_drones_camera(monkeypatch, tmp_path):
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    monkeypatch.setattr(ah, "load_spec", lambda p: _spec())
    monkeypatch.setattr(ah, "make_backend", lambda kind, p, threads=4: _FakeBackend())
    c = ah.DroneCamera.from_json(GOLLUM_JSON, 960)
    assert ah.build_head("amodal_corners", "ort", str(model), camera=c).camera is c
    import gate_detector as gd
    h = ah.build_head("amodal_corners", "ort", str(model))
    assert np.array_equal(h.camera.K, gd.CAMERA_MATRIX) and (h.camera.width, h.camera.height) == (gd.IMG_W, gd.IMG_H)
    assert h.describe()["camera"]["source"] == h.camera.source
