#!/usr/bin/env python3
"""gsc-integrate (2026-10-29): the one point convention, per-row capture times, the camera-fitted map and the measured map
sigma in map_fusion.py. Plain script (or pytest); the C++ twin is held to these by test_map_fusion_native.py.

    python3 flight_client/test_map_fusion_integrate.py

1. to_mid_plane: a face fix moves GATE_DEPTH_HALF_M along its gate normal AWAY from the camera, whichever way the normal was
   published and whichever side the gate is seen from; without a normal along the ray; mid-plane methods and partials untouched;
   idempotent. point_of names the methods.
2. point "mid" fuses a mid-plane map without the 5 cm bias that "as_is" leaves along the gate axis, from both sides of a gate,
   and the start pose from gate 1 lands on the truth.
3. per-row t_cap (capture_epochs, --gate-map-capture-epochs): rows of two capture epochs in one call are fused each at its own epoch, oldest first, exactly as two calls in
   capture order; the records come back in the input order.
4. no late row erases a newer fix: a row captured before an epoch already fused is refused ("late", n_late) and the filter is
   bit for bit where the newer fix left it -- while the same row through the bare rewind would have dropped that fix.
5. the measured map sigma: Noise.V / _partial_R equal the isotropic terms when h = v, and are anisotropic otherwise.
6. the maps: "cam" loads 11 openings, declares the mid-plane, keeps 9t on 9b's plane, and sits within 0.15 m of the survey.
"""
import copy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import aux_heads                                         # noqa: E402
import camera_model                                      # noqa: E402
import eskf15                                            # noqa: E402
import map_fusion as mf                                  # noqa: E402
from aigp.rotations import euler_to_quat                 # noqa: E402

GATES = mf.load_map()
BY = {g["label"]: g for g in GATES}
OFF = np.asarray(camera_model.CAM_OFFSET_BODY, float)
HD = mf.GATE_DEPTH_HALF_M


def filt(p, yaw, sigma_p, yaw_deg=1.0):
    e = eskf15.ESKF15(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -9.80665]), yaw=yaw)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, yaw)
    e.P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    e.P[eskf15.ITH, eskf15.ITH] = np.diag([math.radians(0.5), math.radians(0.5), math.radians(yaw_deg)]) ** 2
    return e


def face_sighting(lab, p_true, yaw, t, method="v2+net+pnp+trusted+outer", flip=False, gates=None):
    """A noiseless 8-corner PnP fix of opening `lab` (its map centre = the MID-PLANE) from the true pose: the centre of the face
    the camera sees, HD nearer along the gate normal; the normal points at the camera (or away, flip)."""
    g = (gates or BY)[lab]
    R = mf.rot_z(yaw)
    n_w = g["axis"] * (1.0 if float((p_true - g["p"]) @ g["axis"]) > 0 else -1.0)     # world normal toward the drone
    face_w = g["p"] + HD * n_w
    rel = R.T @ (face_w - p_true)
    n_b = R.T @ n_w * (-1.0 if flip else 1.0)
    return mf.Sighting(t, rel, n_b, reproj_px=0.5, area_px=2e6 / float(rel @ rel), method=method)


def test_depth_constant():
    assert mf.GATE_DEPTH_HALF_M == aux_heads.GATE_DEPTH_HALF_M == 0.05


def test_point_of_methods():
    face = ["v2+net+pnp+trusted+outer", "v2+net+corners+mixed", "solvepnp", "v2+pnp+trusted+inner", "stack9+pnp",
            "v2+amodal+pnp+trusted+outer", "nf-pair", ""]
    mid = ["v2+amodal+pnp+own", "v2+amodal+pnp+head", "amodal+gsc+k3", "amodal+gsc+k1+alias", "amodal+gsc+full"]
    for m in face:
        assert mf.point_of(mf.Sighting(1.0, [5, 0, 0], method=m)) == "face", m
    for m in mid:
        assert mf.point_of(mf.Sighting(1.0, [5, 0, 0], method=m)) == "mid", m
    p = mf.Partial(np.eye(3)[:, :2], np.eye(2) * 1e-3)
    assert mf.Sighting(1.0, [5, 0, 0], method="gsc", partial=p).point == "mid"
    assert mf.Sighting(1.0, [5, 0, 0], method="solvepnp", point="mid").point == "mid"


def test_to_mid_plane_geometry():
    rng = np.random.default_rng(1)
    for _ in range(200):
        pos = rng.normal(size=3) * 4 + np.array([6.0, 0, 0])
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        for sgn in (1.0, -1.0):
            s = mf.Sighting(1.0, pos.copy(), sgn * n * rng.uniform(0.5, 2.0), method="v2+net+pnp+trusted+outer")
            mf.to_mid_plane(s, OFF)
            away = n if float(n @ (pos - OFF)) > 0 else -n
            assert np.allclose(s.pos_body, pos + HD * away, atol=1e-12), (s.pos_body, pos)
            assert s.point == "mid"
            before = s.pos_body.copy()
            mf.to_mid_plane(s, OFF)                          # idempotent
            assert np.array_equal(before, s.pos_body)
    # no normal: along the ray from the camera, the bearing unchanged
    s = mf.Sighting(1.0, [4.0, 1.0, -0.5], None, range_trusted=False, method="v2+net+corners+mixed")
    u0 = (s.pos_body - OFF) / np.linalg.norm(s.pos_body - OFF)
    r0 = float(np.linalg.norm(s.pos_body - OFF))
    mf.to_mid_plane(s, OFF)
    u1 = (s.pos_body - OFF) / np.linalg.norm(s.pos_body - OFF)
    assert np.allclose(u0, u1, atol=1e-12) and abs(float(np.linalg.norm(s.pos_body - OFF)) - r0 - HD) < 1e-12
    # mid-plane fixes untouched
    for m in ("v2+amodal+pnp+head", "amodal+gsc+k3"):
        s = mf.Sighting(1.0, [4.0, 1.0, -0.5], [-1.0, 0, 0], method=m)
        mf.to_mid_plane(s, OFF)
        assert np.array_equal(s.pos_body, [4.0, 1.0, -0.5])
    # a fusion with point as_is never moves anything
    f = mf.MapFusion(GATES, cam_offset=OFF)
    s = mf.Sighting(1.0, [4.0, 1.0, -0.5], [-1.0, 0, 0], method="solvepnp")
    f.map_point(s)
    assert np.array_equal(s.pos_body, [4.0, 1.0, -0.5]) and s.point == "face"


def _run_side(point, lab, p_true, yaw, flip=False, n=40):
    e = filt(p_true, yaw, sigma_p=0.3)            # on the truth: a consistent fix leaves it there, a biased one pulls it off
    f = mf.MapFusion(GATES, cam_offset=OFF, point=point, tau_c=0.0)
    for k in range(n):
        t = 10.0 + k / 30.0
        r = f.offer([face_sighting(lab, p_true, yaw, t, flip=flip)], e, t)
        assert r.records[0]["status"] == "matched", r.records[0]["status"]
    return np.asarray(e.p, float) - p_true


def test_mid_point_removes_the_axis_bias_both_sides():
    g = BY["1"]
    for side in (1.0, -1.0):                              # in front of the gate and behind it (flown through backwards)
        p_true = g["p"] + side * 4.0 * g["axis"] * -1.0 + np.array([0.0, 0.3, 0.1])
        to_gate = g["p"] - p_true
        yaw = math.atan2(to_gate[1], to_gate[0])
        for flip in (False, True):
            err_mid = _run_side("mid", "1", p_true, yaw, flip)
            err_as = _run_side("as_is", "1", p_true, yaw, flip)
            assert np.linalg.norm(err_mid) < 1e-6, ("mid", side, flip, err_mid)
            # as_is: the face is taken for the centre, the estimate is pulled toward HD along the axis
            along = float(err_as @ g["axis"])
            assert 0.02 < abs(along) < 0.06, ("as_is", side, flip, err_as)


def test_init_from_gate_mid():
    g = BY["1"]
    p_true = g["p"] - 6.0 * g["axis"] + np.array([0.0, 0.4, 0.0])
    yaw = math.atan2(g["axis"][1], g["axis"][0])
    out = {}
    for point in ("as_is", "mid"):
        e = filt(np.zeros(3), 0.0, sigma_p=1.0)
        f = mf.MapFusion(GATES, cam_offset=OFF, point=point)
        ss = [face_sighting("1", p_true, yaw, 5.0)]
        ii = f.init_from_gate(ss, e, "1", 0.0, 0.0)
        out[point] = np.asarray(ii["p0"], float) - p_true
        assert ss[0].point == ("mid" if point == "mid" else "face")
    assert np.linalg.norm(out["mid"]) < 1e-6, out
    assert abs(np.linalg.norm(out["as_is"]) - HD) < 1e-6, out


def _imu(e, t0_us, t1_us, dt_us=5000):
    t = t0_us
    while t < t1_us:
        t += dt_us
        e.predict(np.array([0.0, 0.0, -9.80665]), np.zeros(3), dt_us * 1e-6, t)
    return t


def _pair_setup():
    p_true = BY["1"]["p"] - 5.0 * BY["1"]["axis"]
    yaw = math.atan2(BY["1"]["axis"][1], BY["1"]["axis"][0])
    e = filt(p_true + np.array([0.3, -0.2, 0.05]), yaw, sigma_p=0.5)
    e.seed_from_rest(np.array([0.0, 0.0, -9.80665]), yaw=yaw)
    e.p = p_true + np.array([0.3, -0.2, 0.05])
    _imu(e, 10_000_000, 10_400_000)
    return e, p_true, yaw


def test_per_row_tcap_equals_ordered_calls():
    e1, p_true, yaw = _pair_setup()
    e2 = copy.deepcopy(e1)
    t_a, t_b = 10.200, 10.300
    sa = [face_sighting("1", p_true, yaw, t_a), face_sighting("2", p_true, yaw, t_a)]
    sb = [face_sighting("1", p_true, yaw, t_b)]
    f1 = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True)
    f2 = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True)
    # one call, the NEWER row first in the list
    res = f1.offer([copy.deepcopy(sb[0])] + copy.deepcopy(sa), e1, 10.4)
    # two calls in capture order
    f2.offer(copy.deepcopy(sa), e2, 10.4)
    f2.offer(copy.deepcopy(sb), e2, 10.4)
    for k in ("p", "v", "q", "P"):
        assert np.array_equal(getattr(e1, k), getattr(e2, k)), k
    assert [r["t_cap"] for r in res.records] == [t_b, t_a, t_a]          # input order, each its own t_cap
    assert all(r["accepted"] for r in res.records), [r["status"] for r in res.records]
    assert res.cap_us == int(round(t_b * 1e6))


def test_late_row_cannot_erase_a_newer_fix():
    e, p_true, yaw = _pair_setup()
    f = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True)
    new = f.offer([face_sighting("1", p_true, yaw, 10.300)], e, 10.4)
    assert new.records[0]["accepted"]
    snap = {k: np.array(getattr(e, k), float).copy() for k in ("p", "v", "q", "P")}
    e_bare = copy.deepcopy(e)
    late = f.offer([face_sighting("2", p_true, yaw, 10.250)], e, 10.4)
    assert late.records[0]["status"] == "late" and not late.records[0]["accepted"] and f.n_late == 1
    for k, v in snap.items():
        assert np.array_equal(getattr(e, k), v), k                    # nothing moved
    # the hazard the guard removes: the bare rewind to 10.25 s replays the IMU but not the 10.30 s fix
    f_bare = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True)
    f_bare.offer([face_sighting("2", p_true, yaw, 10.250)], e_bare, 10.4)
    e_ref, _, _ = _pair_setup()
    f_ref = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True)
    f_ref.offer([face_sighting("2", p_true, yaw, 10.250)], e_ref, 10.4)
    assert np.array_equal(e_bare.p, e_ref.p), "the bare rewind erased the newer fix (as gsc-time's audit says)"
    # the same epoch again is not late (the rewind anchor holds the corrected state)
    again = f.offer([face_sighting("2", p_true, yaw, 10.300)], e, 10.4)
    assert again.records[0]["status"] == "matched"
    # a newer frame after the late one fuses normally
    nxt = f.offer([face_sighting("1", p_true, yaw, 10.350)], e, 10.4)
    assert nxt.records[0]["accepted"]
    f.reset()
    assert f.n_late == 0 and f.t_fused_us is None


def test_mixed_call_late_group():
    e, p_true, yaw = _pair_setup()
    f = mf.MapFusion(GATES, cam_offset=OFF, tau_c=0.0, capture_epochs=True)
    f.offer([face_sighting("1", p_true, yaw, 10.300)], e, 10.4)
    res = f.offer([face_sighting("1", p_true, yaw, 10.350), face_sighting("2", p_true, yaw, 10.200)], e, 10.4)
    assert [r["status"] for r in res.records] == ["matched", "late"], [r["status"] for r in res.records]


def test_map_sigma_hv():
    R = mf.rot_z(0.7) @ mf.rot_level(0.05, -0.08)
    s = mf.Sighting(1.0, [5.0, 0.5, -0.3], [-1, 0, 0], method="solvepnp", reproj_px=0.6, area_px=5000.0)
    u = s.pos_body / np.linalg.norm(s.pos_body)
    iso = mf.Noise(map_sigma=0.07)
    ani = mf.Noise(map_sigma=0.5, map_hv=(0.07, 0.07))
    assert np.allclose(iso.V(s, 5.0, u), ani.V(s, 5.0, u, map_cov_body=mf.map_cov_hv(R, ani.map_hv)), atol=1e-15)
    # without map_cov_body the anisotropic noise is the isotropic model (the flag only acts where MapFusion passes it)
    assert np.array_equal(ani.V(s, 5.0, u), mf.Noise(map_sigma=0.5).V(s, 5.0, u))
    hv = mf.MAP_SIGMA_HV_MEASURED
    W = R @ mf.map_cov_hv(R, hv) @ R.T
    assert np.allclose(W, np.diag([hv[0] ** 2, hv[0] ** 2, hv[1] ** 2]), atol=1e-15)
    # partial path
    e, p_true, yaw = _pair_setup()
    U = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 2)))[0]
    ps = mf.Sighting(1.0, [5.0, 0.0, 0.0], method="amodal+gsc+k2", partial=mf.Partial(U, np.eye(2) * 1e-3))
    f_iso = mf.MapFusion(GATES, cam_offset=OFF, partial=True, partial_map_sigma=0.04)
    f_ani = mf.MapFusion(GATES, cam_offset=OFF, partial=True, partial_map_sigma=0.04, map_sigma_hv=(0.04, 0.04))
    f_ani._mcb_part = mf.map_cov_hv(e.R, f_ani.map_sigma_hv)
    assert np.allclose(f_iso._partial_R(ps), f_ani._partial_R(ps), atol=1e-15)
    try:
        mf.MapFusion(GATES, cam_offset=OFF, map_sigma_hv=(0.04, 0.02))
        raise AssertionError("map_sigma_hv without partial accepted")
    except ValueError:
        pass


def test_maps():
    cam = mf.load_map("cam")
    sv = mf.load_map("survey")
    assert len(cam) == 11 and [g["label"] for g in cam] == [g["label"] for g in sv]
    import json
    raw = json.load(open(mf.map_path("cam")))
    assert raw.get("point") == "mid"
    c = {g["label"]: g for g in cam}
    d9 = c["9t"]["p"] - c["9b"]["p"]
    # 9t/9b one plane: one level axis (9t is flown the other way: the opposite sign), 9t over 9b to within the fitted lean
    # (0.36 deg over 2.7 m)
    assert abs(float(d9 @ c["9b"]["axis"])) < 0.03 and abs(float(c["9t"]["axis"] @ c["9b"]["axis"])) > 1.0 - 1e-9, \
        (d9, c["9t"]["axis"], c["9b"]["axis"])
    for a, b in zip(cam, sv):
        assert np.linalg.norm(a["p"] - b["p"]) < 0.15, (a["label"], a["p"] - b["p"])
        assert abs(float(a["axis"] @ b["axis"])) > math.cos(math.radians(3.0))
    assert mf.map_path("survey") == mf.MAP_PATH and mf.load_map(mf.MAP_PATH)[0]["label"] == sv[0]["label"]


def main():
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, str(e)[:2000])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
