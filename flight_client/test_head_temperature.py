"""The pose head's sigma temperature, single or per band of its predicted range (head_temperature.py, DET_NET_AUX_HEAD_T / _T_BANDS).

    python3 -m pytest -q flight_client/test_head_temperature.py

pv6 (2026-10-24) is shipped with T per band of the head's predicted range |t| (1.2:1.19,3.0:1.13,4.8:1.20,6.0:1.34); pv5 with one T
(1.09). The bands are applied where the head runs (tools/sim_racing/amodal_server.py, tools/eval/gen_pose_head.py); this checks the
parser, the band lookup (edges, past the last band), that no bands leaves the single-T arithmetic bit for bit, and NetConfig's keys
and refusals.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import head_temperature as ht                            # noqa: E402

PV6 = "1.2:1.19,3.0:1.13,4.8:1.20,6.0:1.34"


def test_parse():
    assert ht.parse_bands(None) == () and ht.parse_bands("") == () and ht.parse_bands("  ") == () and ht.parse_bands(()) == ()
    assert ht.parse_bands(PV6) == ((1.2, 1.19), (3.0, 1.13), (4.8, 1.20), (6.0, 1.34))
    assert ht.parse_bands(" 1.2 : 1.19 , 3:1.13 ") == ((1.2, 1.19), (3.0, 1.13))
    assert ht.parse_bands([(1.2, 1.19), (3, 1.13)]) == ((1.2, 1.19), (3.0, 1.13))
    assert ht.format_bands(ht.parse_bands(PV6)) == "1.2:1.19,3:1.13,4.8:1.2,6:1.34"
    assert ht.parse_bands(ht.format_bands(ht.parse_bands(PV6))) == ht.parse_bands(PV6)


@pytest.mark.parametrize("bad", ["1.2", "1.2:1.19:3", "a:1", "1.2:x", "3:1.1,1.2:1.2", "1.2:1.1,1.2:1.2", "0:1.1", "-1:1.1",
                                 "1.2:0", "1.2:-1", "nan:1", "1.2:inf", "1.2:1.19,"])
def test_parse_refuses(bad):
    with pytest.raises(ht.TemperatureBandsError):
        ht.parse_bands(bad)


def test_single_refuses():
    assert ht.check_single("1.09") == 1.09
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ht.TemperatureBandsError):
            ht.check_single(bad)


def test_band_lookup():
    b = ht.parse_bands(PV6)
    for r, t in ((0.0, 1.19), (0.5, 1.19), (1.1999, 1.19), (1.2, 1.13), (2.99, 1.13), (3.0, 1.20), (4.79, 1.20), (4.8, 1.34),
                 (5.99, 1.34), (6.0, 1.34), (11.0, 1.34)):
        assert ht.temperature(r, 1.0, b) == t, (r, t)


def test_no_bands_is_the_single_t_bit_for_bit():
    """pv5's path: T 1.09 for every range, the sigmas exactly as before the bands."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        logsig, r = rng.normal(-2.5, 1.0, 3), float(rng.uniform(0.2, 11.0))
        T = ht.temperature(r, 1.09, ht.parse_bands(None))
        assert T == 1.09
        a = np.sqrt(2.0) * np.exp(logsig) * T
        b = np.sqrt(2.0) * np.exp(logsig) * 1.09
        assert a.tobytes() == b.tobytes()


def test_netconfig_keys():
    import gate_net as gn
    c = gn.NetConfig()
    assert (c.aux_head_t, c.aux_head_t_bands) == (1.0, ()), "params.yaml: the single T 1.0, no bands"
    c = gn.NetConfig(DET_NET_AUX_HEAD_T=1.09, DET_NET_AUX_HEAD_T_BANDS=PV6)
    assert c.aux_head_t == 1.09 and c.aux_head_t_bands == ht.parse_bands(PV6)
    for over in (dict(DET_NET_AUX_HEAD_T_BANDS="3:1.1,1.2:1.2"), dict(DET_NET_AUX_HEAD_T=0.0), dict(DET_NET_AUX_HEAD_T_BANDS="1.2")):
        with pytest.raises(gn.NetConfigError, match="DET_NET_AUX_HEAD_T"):
            gn.NetConfig(**over)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
