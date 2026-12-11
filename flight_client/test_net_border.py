"""DET_NET_BORDER_PX (params.yaml; gate_net.corner_slots, net_stage.cpp NetStageConfig::border_px): a net corner closer than this
many tap px to the picture's border is not admitted into the fit (the picture cannot show it; the net parks its guess for a corner
the border cuts on the border). 0 in params.yaml (as flown); the Python and the C++ apply the same band, and the bundle carries it.

    python3 -m pytest -q flight_client/test_net_border.py
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def _read(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


def test_default_off():
    assert re.search(r"^DET_NET_BORDER_PX: 0\.0\s*$", _read("flight_client", "params.yaml"), re.M)


def test_python_band():
    import gate_net as gn
    kp = np.array([[0.0, 100], [3.0, 100], [6.0, 100], [959, 100], [953.0, 100], [500, 2.0], [500, 533.0], [500, 539.0]])
    kc = np.full(8, 0.9)
    _, vis0, _ = gn.corner_slots(kp, kc, 960, 540, 0.3)
    assert vis0.tolist() == [2] * 8                                  # 0: every corner inside the picture, as flown
    uv8, vis8, src8 = gn.corner_slots(kp, kc, 960, 540, 0.3, border_px=6.0)
    assert vis8.tolist() == [0, 0, 2, 0, 2, 0, 2, 0]
    assert np.isnan(uv8[0]).all() and src8[0] == "none" and src8[2] == "net"


def test_cpp_band_and_loaded():
    src = _read("native", "detector_v2", "net_stage.cpp")
    assert "const double bp = nc_.border_px;" in src
    assert "x >= bp && x <= w - 1 - bp && y >= bp &&" in src and "y <= h - 1 - bp" in src
    assert "double border_px = 0.0;" in _read("native", "detector_v2", "net_stage.hpp")
    assert 'sc.border_px = n["border_px"].as<double>()' in _read("ros2_ws", "src", "aigp_nodes", "include", "aigp_nodes", "ml_setup.hpp")
    assert "border_px=float(nc.border_px)" in _read("tools", "ros2", "vision_cfg.py")
