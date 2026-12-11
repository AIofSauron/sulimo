"""--gate-map-bearing-range-ratio (map_fusion.MapFusion bearing_range_ratio): a bearing-only sighting
whose length is a PnP range is not matched to an opening its range disagrees with.

    python3 -m pytest -q flight_client/test_bearing_range_ratio.py

The case is the racing line's (rung 2, 2026-10-14): a far gate's fit, demoted to a bearing, on the
same ray as a near gate, fused as the near one. Here the drone sits 5.3 m south of gate 1 facing it
(gate 1's opening: N 7.32 E 0.91 D -1.39; the drone N 2.0 E 0.91 D -1.39), and the sighting is a
bearing along the ray to gate 1. Gate 2 lies 14.8 m down nearly the same ray (7.3 deg off it), so on
its direction alone the bearing fits both and is `ambiguous` (the flown rule, whatever its length):

    length (PnP)   method            ratio 0 (flown)   ratio 1.5
    31.4 m         hsv+solvepnp      ambiguous         no_match   (5.9x gate 1's 5.3 m, 2.1x gate 2's 14.8)
     6.5 m         hsv+solvepnp      ambiguous         gate 1     (1.23x gate 1; 2.3x off gate 2: resolved)
    31.4 m         hsv+bbox-only     ambiguous         ambiguous  (no PnP range: its length means nothing)
    31.4 m         v2+pnp+outer      ambiguous         no_match

and the C++ fusion (map_fusion_native) gives the same records, bit for bit.
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import eskf15                                             # noqa: E402
import map_fusion as mf                                   # noqa: E402
from aigp.rotations import euler_to_quat                  # noqa: E402

GATES = mf.load_map()
BY = {g["label"]: g for g in GATES}
OFF = np.array([0.12, 0.02, 0.013])


def _filter(p, sigma_p=0.3, cls=eskf15.ESKF15):
    e = cls(spawn_yaw=0.0)
    e.seed_from_rest(np.array([0.0, 0.0, -9.80665]), yaw=0.0)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, 0.0)
    e.P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    e.P[eskf15.ITH, eskf15.ITH] = np.diag([math.radians(0.5)] * 3) ** 2
    return e


P = np.array([BY["1"]["p"][0] - 5.3, BY["1"]["p"][1], BY["1"]["p"][2]])


def _bearing(length, method):
    rel = BY["1"]["p"] - P - OFF                     # level, yaw 0: body = world
    u = rel / np.linalg.norm(rel)
    return mf.Sighting(10.0, OFF + u * length, None, range_trusted=False, area_px=4000.0, method=method,
                       reproj_px=0.3)


CASES = [(31.4, "hsv+solvepnp", ("ambiguous", None), ("no_match", None)),
         (6.5, "hsv+solvepnp", ("ambiguous", None), ("bearing", "1")),
         (31.4, "hsv+bbox-only", ("ambiguous", None), ("ambiguous", None)),
         (31.4, "v2+pnp+outer", ("ambiguous", None), ("no_match", None))]


def _offer(cls_fusion, cls_filter, ratio, length, method):
    f = cls_fusion(GATES, cam_offset=OFF, bearing_range_ratio=ratio, sigma_p0=0.5)
    e = _filter(P, cls=cls_filter)
    return f.offer([_bearing(length, method)], e, 10.0).records[0], e


@pytest.mark.parametrize("length,method,flown,with_ratio", CASES)
def test_python(length, method, flown, with_ratio):
    for ratio, want in ((0.0, flown), (1.5, with_ratio)):
        rec, _ = _offer(mf.MapFusion, eskf15.ESKF15, ratio, length, method)
        assert rec["status"] == want[0], (ratio, length, method, rec["status"], rec["gate"], rec["nis"])
        if want[1] is not None:
            assert rec["gate"] == want[1] and rec["accepted"], (ratio, rec)
        else:
            assert not rec["accepted"]


def test_pnp_length():
    assert mf.pnp_length(_bearing(1.0, "hsv+edges+solvepnp")) and mf.pnp_length(_bearing(1.0, "v2+pnp+trusted+outer"))
    assert not any(mf.pnp_length(_bearing(1.0, m)) for m in ("hsv+bbox-only", "hsv+centroid", "hsv+chamfer",
                                                                "hsv+nf-pair", "v2+corners+mixed"))


def test_ratio_bounds():
    for bad in (1.0, 0.5, -2.0):
        with pytest.raises(ValueError, match="bearing_range_ratio"):
            mf.MapFusion(GATES, bearing_range_ratio=bad)
    mf.MapFusion(GATES, bearing_range_ratio=0.0)


def test_cpp_agrees():
    try:
        import eskf15_native
        import map_fusion_native
    except ImportError as e:
        pytest.skip("native fusion not built: %s" % e)
    full = eskf15_native.make_full_class(eskf15, eskf15_native.make_native_class(eskf15))
    keys = ("status", "gate", "accepted", "nis", "nis2", "nis_f")
    for length, method, flown, with_ratio in CASES:
        for ratio in (0.0, 1.5):
            a, ea = _offer(mf.MapFusion, eskf15.ESKF15, ratio, length, method)
            b, eb = _offer(map_fusion_native.NativeMapFusion, full, ratio, length, method)
            for k in keys:
                x, y = a[k], b[k]
                same = (x == y) or (isinstance(x, float) and isinstance(y, float) and x != x and y != y)
                assert same, (ratio, length, method, k, x, y)
            assert np.array_equal(np.asarray(ea.p), np.asarray(eb.p)), (ratio, length, method, ea.p, eb.p)
    with pytest.raises(ValueError, match="bearing_range_ratio"):
        map_fusion_native.NativeMapFusion(GATES, bearing_range_ratio=1.0)
