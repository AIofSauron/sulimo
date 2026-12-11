"""Gate 9 as one rigid object (gate_nine_rigid.py, gate_nine_stage.py): the numbers it must give.

Synthetic stacks with a known pose, projected through Gollum's tap camera, split into the two candidates a
detector would give (the bottom frame's eight slots with its interface pair DERIVED, the top frame's eight
slots with the interface MEASURED), then solved.

  1. The model: 14 distinct points, the shared bar's ends are b's outer TL/TR and t's outer BL/BR.
  2. Noiseless: the pose comes back to 1e-4 m / 0.01 deg at 6, 8 and 10 m, on and off the axis.
  3. The field of view is the limit: at 3 m the top frame has no corner in the frame at 3 m and the joint
     fit is refused ("one candidate's corners only"), not guessed.
  4. 1 px of corner noise: the scatter of the fitted range and height matches the covariance the fit reports
     (0.77 and 0.92 of it; the model assumes 1.5 px on line corners).
  5. The candidates' own slot labels do not matter: the top candidate's slots rotated by two still solve to
     1 cm, and `n_relabelled` says so.
  6. One candidate is ambiguous (9b or 9t, 2.7 m apart) and is refused.
  7. The stage: a row 17 % long on the stack takes the joint pose (and says what it read), a row that agrees,
     a row of another gate and a row outside the stack's box are untouched; the joint sighting carries a
     body-frame position that equals the independent camera -> body conversion, and its covariance.
  8. Off is off: params default False, and the V3 preset does not turn it on.
"""
import math
import os
import types

import numpy as np

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_nine_rigid")

HERE = os.path.dirname(os.path.abspath(__file__))

import gate_nine_rigid as G                           # noqa: E402


# the two helpers below are tools/gate_nine/conditioning.py's (the study is at the tag archive/pq2-full-research)
def gollum_tap_k():
    import json
    d = json.load(open(os.path.join(os.path.dirname(HERE), "calibration", "gollum", "camera_intrinsics.json")))
    k = np.array(d["camera_matrix"], float)
    s = 0.5
    return np.array([[k[0, 0] * s, 0, k[0, 2] * s], [0, k[1, 1] * s, k[1, 2] * s], [0, 0, 1.0]])


def stack_pose(cam_h, dist, az_deg, pitch_deg):
    """Stack frame -> camera. The camera is `dist` m from the plane along the axis, offset sideways so the
    line of sight to the stack's bottom-opening centre makes az_deg with the plane's normal, at height
    cam_h above the ground (9b's centre is 1.394 m up, so the stack frame's y is height - 1.394), looking
    at the opening's column with the mount's pitch (up positive) added."""
    base = np.diag([1.0, -1.0, -1.0])
    yaw = math.radians(az_deg)
    ry = np.array([[math.cos(yaw), 0, math.sin(yaw)], [0, 1, 0], [-math.sin(yaw), 0, math.cos(yaw)]])
    ph = math.radians(pitch_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(ph), -math.sin(ph)], [0, math.sin(ph), math.cos(ph)]])
    R = rx @ ry @ base
    cam = np.array([dist * math.tan(yaw), cam_h - 1.394, dist])
    return R, -R @ cam


K = gollum_tap_k()
CFG = G.StackConfig()


def stack_sets(R, t, k=K, margin=3.0, noise=0.0, rng=None, w=960, h=540, dist=None):
    """The two candidates' CornerSets of a stack at pose (R, t): b = frame b's slots with the interface pair
    derived (dropped by the solver), t = frame t's slots. Corners outside the frame are absent."""
    pr, pc = G._project(G.MODEL_PTS, R, t, k)
    if dist is not None:                        # what the lens does: distorted pixels
        import cv2
        rv, _ = cv2.Rodrigues(R)
        pr = cv2.projectPoints(G.MODEL_PTS.reshape(-1, 1, 3), rv, t.reshape(3, 1), k, np.asarray(dist, float))[0].reshape(-1, 2)
    sets = []
    for f in ("b", "t"):
        uv = np.full((8, 2), np.nan)
        vis = np.zeros(8, int)
        src = ["none"] * 8
        for s in range(8):
            i = G.SLOT_ID[f][s]
            u = pr[i].copy()
            if noise:
                u = u + rng.normal(size=2) * noise
            if pc[i, 2] > 0.2 and margin <= u[0] <= w - margin and margin <= u[1] <= h - margin:
                uv[s], vis[s] = u, 2
                src[s] = "quad+refined" if s < 4 else "line+refined"
        if f == "b":
            for s in (4, 5):                      # the interface from the bottom frame alone: derived
                src[s] = "derived"
        ok = np.isfinite(uv[:, 0])
        bb = (float(np.nanmin(uv[:, 0])), float(np.nanmin(uv[:, 1])), float(np.nanmax(uv[:, 0])), float(np.nanmax(uv[:, 1]))) if ok.any() else (0, 0, 0, 0)
        sets.append(G.CornerSet(uv, vis, tuple(src), bb, f))
    return sets


def pose(dist, az=0.0, cam_h=1.394, pitch=1.27):
    R, t = stack_pose(cam_h, dist, az, pitch)
    return R, t, np.asarray(R @ np.array([0.0, -1.0, 0.0]))        # gravity: the stack's down, in the camera


def err(fit, R, t):
    cam_fit, cam_true = -fit.R.T @ fit.tvec, -R.T @ t
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(fit.R[:, 2] @ R[:, 2])))))
    return float(np.linalg.norm(cam_fit - cam_true)), ang


def test_model():
    assert G.MODEL_PTS.shape == (14, 3), G.MODEL_PTS.shape
    assert G.SLOT_ID["b"][4] == G.SLOT_ID["t"][7] == 4 and G.SLOT_ID["b"][5] == G.SLOT_ID["t"][6] == 5
    assert abs(G.MODEL_PTS[12, 1] - (G.OUTER_M * 1.5)) < 1e-9 and abs(G.MODEL_PTS[4, 1] - G.OUTER_M / 2) < 1e-9


def test_noiseless_recovery():
    for dist in (6.0, 8.0, 10.0):
        for az in (0.0, 20.0):
            R, t, down = pose(dist, az)
            fit, why = G.find_stack(stack_sets(R, t), K, None, down, CFG)
            assert why == "ok", (dist, az, why)
            e_pos, e_ang = err(fit, R, t)
            assert e_pos < 1e-4 and e_ang < 0.01, "range %g az %g: camera off %.2e m, normal %.2e deg" % (dist, az, e_pos, e_ang)
            assert fit.n_sets_used == 2 and fit.anchor == "b" and not fit.ambiguous


def test_field_of_view_is_the_limit():
    R, t, down = pose(3.0)
    sets = stack_sets(R, t)
    n_top = int(np.isfinite(sets[1].uv8[:, 0]).sum())
    assert n_top == 0, "expected the top frame out of the 3 m frame (measured: 0 corners at 2.5-3.5 m, 2 at 4-5 m, 4 at 6 m), it has %d in" % n_top
    fit, why = G.find_stack(sets, K, None, down, CFG)
    assert why == "one candidate's corners only", why


def test_noise_matches_covariance():
    """1 px on every coordinate (the model assumes 1 px on quad corners and 1.5 px on line corners, so the reported
    sigma is a little conservative: measured scatter / reported 0.77-0.80 in range and 0.92 in height at 6-10 m)."""
    R, t, down = pose(8.0)
    rng = np.random.default_rng(3)
    rs, sig, hs, hsig = [], [], [], []
    for _ in range(200):
        fit, why = G.find_stack(stack_sets(R, t, noise=1.0, rng=rng), K, None, down, CFG)
        if fit is None or not fit.ok:
            continue
        rs.append(float(np.linalg.norm(fit.centre_cam("b"))) - float(np.linalg.norm(t)))
        sig.append(fit.range_sigma("b"))
        c, cc = fit.camera_in_stack()
        hs.append(float(c[1]))
        hsig.append(math.sqrt(cc[1, 1]))
    assert len(rs) >= 180, len(rs)
    r_range, r_height = float(np.std(rs) / np.mean(sig)), float(np.std(hs) / np.mean(hsig))
    assert 0.65 <= r_range <= 0.95, "range: scatter / reported sigma %.2f (scatter %.1f cm, reported %.1f cm; measured 0.77)" % (r_range, 100 * np.std(rs), 100 * np.mean(sig))
    assert 0.78 <= r_height <= 1.08, "height: scatter / reported sigma %.2f (scatter %.1f cm, reported %.1f cm; measured 0.92)" % (r_height, 100 * np.std(hs), 100 * np.mean(hsig))


def test_labels_do_not_matter():
    R, t, down = pose(8.0, 10.0)
    sets = stack_sets(R, t)
    top = sets[1]
    rot = np.roll(np.arange(8), 2)
    sets[1] = G.CornerSet(top.uv8[rot], np.asarray(top.vis8)[rot], tuple(np.asarray(top.src8, object)[rot]), top.bbox, "t")
    fit, why = G.find_stack(sets, K, None, down, CFG)
    assert why == "ok", why
    e_pos, _ = err(fit, R, t)
    assert e_pos < 0.01 and fit.n_relabelled >= 2, "camera off %.3f m, relabelled %d" % (e_pos, fit.n_relabelled)


def test_one_candidate_is_refused():
    R, t, down = pose(8.0)
    fit, why = G.find_stack(stack_sets(R, t)[:1], K, None, down, CFG)
    assert why.startswith("candidates: 1"), why
    both = stack_sets(R, t)
    empty_top = G.CornerSet(np.full((8, 2), np.nan), np.zeros(8, int), ("none",) * 8, (0, 0, 0, 0), "t")
    fit, why = G.find_stack([both[0], empty_top], K, None, down, CFG)
    assert why == "one candidate's corners only", why


# ------------------------------------------------------------------------------ the stage ------
def gd_module():
    import gate_detector as gd
    return gd


def fake_gc(cs):
    return types.SimpleNamespace(uv8=cs.uv8, vis8=cs.vis8, src8=cs.src8, pose_trusted=False, cand=types.SimpleNamespace(bbox=cs.bbox, cid=cs.tag))


def expected_body(gd, c_cv):
    """The camera -> body conversion written out (module camera = fwd z, right x, down y; the mount tilt about
    the body y axis; the lever arm added to a position)."""
    ct, st = math.cos(gd.CAMERA_TILT), math.sin(gd.CAMERA_TILT)
    x, y, z = c_cv[2], c_cv[0], c_cv[1]
    return np.array([ct * x + st * z, y, -st * x + ct * z]) + np.asarray(gd.CAM_OFFSET_BODY, float)


def row(gd, pos, box, method="hsv+partial", sigma=0.2):
    pos = np.asarray(pos, float)
    r = float(np.linalg.norm(pos))
    return gd.GateObservation(range_m=r, bearing_az_rad=math.atan2(pos[1], pos[0]), bearing_el_rad=math.atan2(pos[2], pos[0]),
                              pos_body_xyz=pos.copy(), bbox_used=box, method=method, normal_body_xyz=np.array([-1.0, 0.0, 0.0]),
                              reproj_error_px=0.5, area_px=1000.0, reliable=True, range_trusted=True, range_sigma_m=sigma)


def stage_case(gd, dist=8.0):
    # the stage reads the detector module's camera: build the stack at ITS K, in its frame size
    Kg = np.asarray(gd.CAMERA_MATRIX, float)
    w, h = int(round(Kg[0, 2] * 2)), int(round(Kg[1, 2] * 2))
    R, t = stack_pose(1.394, dist, 0.0, 1.27)
    sets = stack_sets(R, t, k=Kg, w=w, h=h, dist=gd.DIST_COEFFS)
    down = np.asarray(R @ np.array([0.0, -1.0, 0.0]))
    return Kg, R, t, down, sets


def test_stage_replaces_and_publishes():
    import gate_nine_stage as S
    gd = gd_module()
    Kg, R, t, down, sets = stage_case(gd)
    pos_b = expected_body(gd, t)
    box = (sets[0].bbox[0] - 5, sets[0].bbox[1] - 5, sets[1].bbox[2] + 5, sets[0].bbox[3] + 5)
    long_row = row(gd, pos_b * 1.17, box)                               # 17 % long, the bearing right
    agree = row(gd, pos_b + np.array([0.03, 0.0, 0.02]), box, method="v2+pnp+trusted+outer", sigma=0.05)
    other = row(gd, pos_b + np.array([0.0, 3.5, 0.0]), box)             # about 24 deg off to the side
    outside = row(gd, pos_b * 1.17, (box[2] + 50, box[1], box[2] + 300, box[3]))
    gcs = [fake_gc(s) for s in sets]
    out = S.apply(gd, [long_row, agree, other, outside], gcs, types.SimpleNamespace(down_cv=down), suppress=True)
    assert len(out) == 5, "the joint sighting is added once: %d rows" % len(out)
    stack = [o for o in out if o.method == S.METHOD]
    assert len(stack) == 1
    s = stack[0]
    assert np.linalg.norm(s.pos_body_xyz - pos_b) < 1e-3, "joint position off by %.4f m" % np.linalg.norm(s.pos_body_xyz - pos_b)
    assert abs(s.range_m - np.linalg.norm(pos_b)) < 1e-3
    assert s.external_pose_cov[0].shape == (3, 3) and np.allclose(s.external_pose_cov[0], s.external_pose_cov[0].T)
    assert min(np.linalg.eigvalsh(s.external_pose_cov[0])) > 0
    u = s.pos_body_xyz / np.linalg.norm(s.pos_body_xyz)
    assert abs(math.sqrt(u @ s.external_pose_cov[0] @ u) - s.range_sigma_m) < 1e-9
    assert np.linalg.norm(long_row.pos_body_xyz - pos_b) < 1e-3 and "replaced" in long_row.localize_reason, \
        (np.linalg.norm(long_row.pos_body_xyz - pos_b), getattr(long_row, "localize_reason", None))
    assert np.linalg.norm(agree.pos_body_xyz - (pos_b + np.array([0.03, 0.0, 0.02]))) < 1e-12, "an agreeing row was touched"
    assert np.linalg.norm(other.pos_body_xyz - (pos_b + np.array([0.0, 3.5, 0.0]))) < 1e-12, "another gate's row was touched"
    assert np.linalg.norm(outside.pos_body_xyz - pos_b * 1.17) < 1e-12, "a row outside the stack's box was touched"
    # suppress off: the sighting is added, nothing replaced
    long2 = row(gd, pos_b * 1.17, box)
    out = S.apply(gd, [long2], gcs, types.SimpleNamespace(down_cv=down), suppress=False)
    assert len(out) == 2 and np.linalg.norm(long2.pos_body_xyz - pos_b * 1.17) < 1e-12


def test_off_by_default():
    import detector_presets
    gd = gd_module()
    assert params.default("DET_V3_STACKED_RIGID") is False and params.default("DET_NET_STACKED_RIGID") is False
    assert gd.V3_STACKED_RIGID is False and gd.NET_STACKED_RIGID is False
    assert "DET_V3_STACKED_RIGID" not in detector_presets.preset_params("V3")


def test_select_sets_keeps_the_top_frame():
    """Eight nested copies of the bottom frame (a segmenter does this) and one two-corner top candidate: the cap
    keeps the top candidate, which adds the corners the copies lack, and at most max_sets in all."""
    R, t, down = pose(6.0)
    b, top = stack_sets(R, t)
    copies = [G.CornerSet(b.uv8 + 0.4 * (k % 2), b.vis8, b.src8, b.bbox, "b%d" % k) for k in range(8)]
    sets = copies[:4] + [top] + copies[4:]
    cfg = G.StackConfig(max_sets=3)
    keep = G.select_sets(sets, cfg)
    assert len(keep) == 2 and 4 in keep, "kept %s (the top candidate is index 4; the copies add no new corner after the first)" % keep
    assert keep == [0, 4], keep
    assert G.select_sets(sets, G.StackConfig(max_sets=20)) == list(range(9))


# ------------------------------------------------------------------- the learned detector's hook ---
class _Net:
    sha256 = "abcdef0123456789" * 4

    def __init__(self, n):
        self.n = n

    def infer(self, img):
        import gate_net as gn
        k = self.n
        return gn.NetFrame(np.linspace(0.9, 0.5, k), np.zeros((k, 4)), np.zeros((k, 8, 2)), np.ones((k, 8)), k, dict(total=1.0))


class _Sub:
    def __init__(self, published):
        self.published = published
        self._v2_frame = self._v2_gcs = None

    def _v2_published(self, img):
        return list(self.published)

    def _far_bound(self, obs):
        return obs


class _Det:
    def _observe_all_v1pv2(self, detections, img):
        return []


def test_learned_hook(monkeypatch):
    """DET_NET_STACKED_RIGID: LearnedStage.observe adds the stack's sighting and replaces the net's wrong row; with the
    switch off the net's rows come back untouched."""
    import gate_net as gn
    gd = gd_module()
    Kg, R, t, down, sets = stage_case(gd)
    pos_b = expected_body(gd, t)
    box = (sets[0].bbox[0] - 5, sets[0].bbox[1] - 5, sets[1].bbox[2] + 5, sets[0].bbox[3] + 5)
    gcs = [fake_gc(s) for s in sets]
    monkeypatch.setattr(gn, "gate_corners", lambda nf, img, K, dist, cc, **kw: gcs)

    def stage(rows):
        st = gn.LearnedStage.__new__(gn.LearnedStage)
        st.cfg = gn.NetConfig(DET_NET_FALLBACK="off")
        st.fallback = gn.FALLBACKS["off"]()
        st.net, st.engine8, st.sub = _Net(len(gcs)), "abcdef01", _Sub(rows)
        st.n_frames = st.n_fallback = st.n_net = 0
        st.last = None
        return st

    img = np.zeros((540, 960, 3), np.uint8)
    wrong = row(gd, pos_b * 1.17, box, method="v2+pnp")
    out = stage([wrong]).observe(_Det(), [], img)
    assert len(out) == 1 and out[0] is wrong and np.linalg.norm(wrong.pos_body_xyz - pos_b * 1.17) < 1e-12, "off must be off"
    monkeypatch.setattr(gd, "NET_STACKED_RIGID", True)
    wrong = row(gd, pos_b * 1.17, box, method="v2+pnp")
    out = stage([wrong]).observe(_Det(), [], img)
    assert len(out) == 2 and [o.method for o in out].count("stack9+pnp") == 1, [o.method for o in out]
    assert np.linalg.norm(wrong.pos_body_xyz - pos_b) < 5e-3, "the net's wrong row is off the joint pose by %.4f m" % np.linalg.norm(wrong.pos_body_xyz - pos_b)
