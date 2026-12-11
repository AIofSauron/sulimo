"""det-closemodes (diagnostics/2026-10-25_aligned_fallback_design/step3/progress.md [closemodes]): the two opt-in fixes.

1. DET_V2_RING_SPAN: gate_detector.ring_span_ok -- a pose's fit spans a ring iff >= 3 of its corners are one ring's; the flag is off
   in params.yaml (as flown). The C++ twin (publish_v2.cpp ring_span_ok) is held to the Python on a real log by
   tools/amodal_corners/gsc/closemodes/runners/parity.sh (the C++ publisher, --native-det on, against the Python one: row-identical,
   flag off and on).
2. --gate-map-row-cov: map_fusion.Noise(row_cov) -- off, V is the fixed model as always; on, a ranged sighting's own position
   covariance bounds its along/across sigmas from below, never narrows one, and a sighting without a covariance or a bearing is
   untouched; the C++ fusion refuses it (Python only so far).

    python3 flight_client/test_closemodes.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import map_fusion as mf                                   # noqa: E402

CAM = np.zeros(3)


# ---------------------------------------------------------------------------- 1. ring span
def _ring_span_ok():
    """gate_detector.ring_span_ok, read from the source so the test needs neither params nor the native modules"""
    import ast
    src = open(os.path.join(HERE, "gate_detector.py")).read()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ring_span_ok")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "gate_detector.py", "exec"), ns)
    return ns["ring_span_ok"]


def test_ring_span_ok():
    ok = _ring_span_ok()
    m = lambda s: np.array([c == "x" for c in s])        # noqa: E731  slots inner TL TR BR BL, outer TL TR BR BL
    for s in ("xxxx....", "....xxxx", "xxxxxxxx", "x.xx..xx", "xxx.x...", ".xx.xxx.", "xxx.....", ".....xxx", "x.xx...x"):
        assert ok(m(s)), s
    for s in ("..xx..xx", "xx..xx..", ".xx..xx.", "x..xx..x", "xx..x...", "x...x...", "........"):
        assert not ok(m(s)), s
    assert ok(None)                                       # no mask: judged as before


def test_ring_span_default_off():
    for line in open(os.path.join(HERE, "params.yaml")):
        if line.startswith("DET_V2_RING_SPAN:"):
            assert line.split(":", 1)[1].strip().lower() == "false", line
            return
    raise AssertionError("DET_V2_RING_SPAN not in params.yaml")


# ---------------------------------------------------------------------------- 2. the row covariance in the fixed model
def _sight(cov=None, trusted=True, rs=None):
    return mf.Sighting(0.0, [2.4, 0.5, -0.3], [-1.0, 0.0, 0.0], range_trusted=trusted, range_sigma_m=rs, reproj_px=0.6,
                       area_px=90000.0, method="v2+amodal+pnp+own", pos_cov_body=cov)


def test_row_cov_off_is_identity():
    C = np.diag([0.09, 0.04, 0.02])
    for kw in (dict(), dict(r_floor=mf.FLOORS_MEASURED[0], t_floor=mf.FLOORS_MEASURED[1])):
        a, b = mf.Noise(**kw), mf.Noise(row_cov=False, **kw)
        for s in (_sight(C, rs=0.35), _sight(None, rs=0.35), _sight(C, trusted=False)):
            assert np.array_equal(a.V(s), b.V(s))
            assert np.array_equal(a.V(s), a.V(_sight(None, trusted=s.range_trusted, rs=s.range_sigma_m)))


def test_row_cov_bounds_from_below():
    fl = dict(r_floor=mf.FLOORS_MEASURED[0], t_floor=mf.FLOORS_MEASURED[1])
    n0, n1 = mf.Noise(**fl), mf.Noise(row_cov=True, **fl)
    s_r = 0.15 * 2.47
    C = np.eye(3) * s_r ** 2                              # the amodal own pose's sigma_frac 0.15 x range on every axis
    s = _sight(C, rs=s_r)
    v0, v1 = n0.V(s), n1.V(s)
    u = np.asarray(s.pos_body) / np.linalg.norm(s.pos_body)
    w = np.cross(u, [0.0, 0.0, 1.0])
    w /= np.linalg.norm(w)
    assert abs(u @ v1 @ u - u @ v0 @ u) < 1e-12           # along: range_sigma_m already the covariance's
    assert w @ v1 @ w - n1.map_sigma ** 2 > 10 * (w @ v0 @ w - n0.map_sigma ** 2)   # across: 5 cm (k_t x r) -> 37 cm
    assert abs(math.sqrt(w @ v1 @ w - n1.map_sigma ** 2) - s_r) < 1e-9         # across sigma = the covariance's
    # never narrower: a tiny covariance leaves the fixed model's sigmas
    t = _sight(np.eye(3) * 1e-8, rs=0.05)
    assert np.allclose(n1.V(t), n0.V(t))
    # a sighting without one, and a bearing, are untouched
    for x in (_sight(None, rs=0.05), _sight(C, trusted=False)):
        assert np.array_equal(n1.V(x), n0.V(x))
    a, c = mf.row_cov_sigmas(np.diag([4.0, 1.0, 9.0]), [1.0, 0.0, 0.0])
    assert (a, c) == (2.0, 3.0)
    assert mf.row_cov_sigmas(np.full((3, 3), np.nan), [1.0, 0.0, 0.0]) is None


def test_row_cov_flag():
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "onboard"))
    from seqlib.map_noise import map_noise
    from types import SimpleNamespace as NS
    base = dict(gate_map_main_sigma_hv_v=tuple(mf.MAP_SIGMA_HV_MEASURED), gate_map_pose_cov=False)
    n0, n1 = map_noise(NS(**base)), map_noise(NS(gate_map_row_cov=False, **base))
    assert vars(n0) == vars(n1) and n0.row_cov is False
    n2 = map_noise(NS(gate_map_row_cov=True, gate_map_floors="measured", **base))
    assert n2.row_cov is True and (n2.r_floor, n2.t_floor) == mf.FLOORS_MEASURED
    try:
        import map_fusion_native
        map_fusion_native.NativeMapFusion(mf.load_map(), noise=n2, cam_offset=CAM)
        # the C++ fusion carries it since the GPN port (2026-11-08): V bit for bit in
        # test_map_fusion_native.test_row_cov_noise_bitwise, whole sessions in test_gpn_frames
    except ImportError:
        pass


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as ex:
                fails += 1
                print("FAIL", name, str(ex)[:2000])
    sys.exit(1 if fails else 0)
