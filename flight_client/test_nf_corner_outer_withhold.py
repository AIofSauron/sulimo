"""DET_V3_NF_CORNER_OUTER_WITHHOLD: the near-field 'corner-outer' bearing leaves the published list, and nothing else does.

`gate_detector.nf_corner_outer_withheld(o)` is the rule (the comment above it in gate_detector.py: on the closed-loop
Gazebo flights its fused bearings were 10 deg off at the median and one in five on the wrong gate).

  1. hsv+nf-corner-outer is withheld; every other near-field feature (corner-inner, pair, strip-beam, edge-beam),
     the centroid and the fits are kept.
  2. Off by default in params.yaml, on in the V3 preset, and carried in the C++ frame's configuration
     (gate_native.frame_config), which the worker and the ROS node's FrameDriver both read.
The C++ (FrameV1pV2::frame) against the worker: flight_client/test_frame_driver_native.py
--param DET_V3_NF_CORNER_OUTER_WITHHOLD=1 over 0185's frames 2140-2230, where the feature publishes.
"""
import types

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_nf_corner_outer_withhold")

import gate_detector as gd                            # noqa: E402


def ob(method):
    return types.SimpleNamespace(method=method)


def test_only_corner_outer_is_withheld():
    assert gd.nf_corner_outer_withheld(ob("hsv+nf-corner-outer"))
    for m in ("hsv+nf-corner-inner", "hsv+nf-pair", "hsv+nf-strip-beam", "hsv+nf-edge-beam", "hsv+centroid",
              "hsv+bbox-only", "hsv+edges+solvepnp", "v2+corners+mixed", "v2+pnp+trusted+outer", ""):
        assert not gd.nf_corner_outer_withheld(ob(m)), m
    assert not gd.nf_corner_outer_withheld(types.SimpleNamespace())


def test_off_by_default_on_in_the_preset():
    import detector_presets as dp
    assert params.default("DET_V3_NF_CORNER_OUTER_WITHHOLD") is False
    assert gd.V3_NF_CORNER_OUTER_WITHHOLD is False
    assert dp.PRESETS["V3"][1]["DET_V3_NF_CORNER_OUTER_WITHHOLD"] is True
    assert "DET_V3_NF_CORNER_OUTER_WITHHOLD" in dp.ARM_KEYS


def test_frame_config_carries_it(monkeypatch):
    import gate_native
    det = types.SimpleNamespace(near_clip_min_area_px=8000.0, max_range_m=30.0)
    for v in (False, True):
        monkeypatch.setattr(gd, "V3_NF_CORNER_OUTER_WITHHOLD", v)
        try:
            cfg = gate_native.frame_config(det, gd)
        except AttributeError as e:          # a field of a real detector this stub lacks: the key is all we test
            raise AssertionError("frame_config needs more of the detector: %r" % (e,))
        assert cfg["nf_corner_outer_withhold"] is v


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
