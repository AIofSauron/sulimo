"""DET_V2_BEARING_NO_NORMAL (params.yaml; gate_detector.V2_BEARING_NO_NORMAL, publish_v2.cpp PublishConfig::bearing_no_normal): a
v2 / net pose whose range the detector does not trust goes out as a bearing without its normal. Off in params.yaml (as flown); the
Python and the C++ apply it at the same place (after every range rule of the pose branch) and the native config carries it.

    python3 -m pytest -q flight_client/test_bearing_no_normal.py
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _read(*p):
    with open(os.path.join(ROOT, *p), encoding="utf-8") as f:
        return f.read()


def test_default_off():
    assert re.search(r"^DET_V2_BEARING_NO_NORMAL: false\s*$", _read("flight_client", "params.yaml"), re.M)


def test_python_after_every_range_rule():
    src = _read("flight_client", "gate_detector.py")
    i_far = src.index("if DET_V2_FAR_BEARING and range_m > _V2_FAR_BEARING_WINDOW_M:")
    i_rule = src.index("if V2_BEARING_NO_NORMAL and not range_trusted:")
    i_else = src.index("# No pose: still a real sighting, so emit the BEARING.")
    assert i_far < i_rule < i_else
    assert "normal_body = None" in src[i_rule:i_else]


def test_cpp_after_every_range_rule_and_loaded():
    src = _read("native", "detector_v2", "publish_v2.cpp")
    i_far = src.index("if (cfg_.far_bearing && o.range_m > cfg_.far_bearing_window_m) o.range_trusted = false;")
    i_rule = src.index("if (cfg_.bearing_no_normal && !o.range_trusted) o.has_normal = false;")
    i_else = src.index("cam_.backproject_bbox(", i_far)
    assert i_far < i_rule < i_else
    assert "bool bearing_no_normal = false;" in _read("native", "detector_v2", "publish_v2.hpp")
    assert 'c.bearing_no_normal = a.flag("bearing_no_normal")' in _read("native", "detector_v2", "config_load_v2.hpp")
    assert "bearing_no_normal=bool(gd.V2_BEARING_NO_NORMAL)" in _read("flight_client", "gate_native.py")
