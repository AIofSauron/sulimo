"""flight_client/v3_tune.py: the sweep tunables (docs/V3_XRAY.md "Sweep harness").

  1. every TUNABLES default is the stage's own: the Python dataclass for a dataclass field, the
     gate_v2_core.hpp struct initialiser for a C++-only corners field, mask_config() for the mask;
  2. with every key null the config dict is the one built without v3_tune (same objects, no keys);
  3. a set key reaches the dict, and only its own field moves.
"""
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import params  # noqa: E402
import v3_tune as T  # noqa: E402


def _classes():
    import gate_corners_v2
    import gate_localize_filter_v2
    import gate_segment_v2
    import gate_verdict_v2
    return dict(segment=gate_segment_v2.SegmentConfig(), corners=gate_corners_v2.CornerConfig(),
                verdict=gate_verdict_v2.VerdictConfig(), localize=gate_localize_filter_v2.LocalizeConfig())


def test_defaults_are_the_stages_own():
    import gate_v2_native as n
    objs = _classes()
    hpps = n._hpp_defaults()
    hpp_of = dict(corners=hpps["CornerConfig"], verdict=hpps["VerdictConfig"])
    mask = n.mask_config()
    bad = []
    for key, st, field, conv, d, cpp in T.TUNABLES:
        if st == "mask":
            got = mask[field]
        elif cpp:
            got = conv(float(hpp_of[st][field])) if conv is not bool else hpp_of[st][field]
        else:
            got = getattr(objs[st], field)
        if abs(float(got) - float(d)) > 1e-12:
            bad.append(f"{key}: v3_tune says {d}, the stage says {got}")
    assert not bad, "\n".join(bad)
    assert len(T.TUNABLES) == 43, f"43 tunables expected, {len(T.TUNABLES)} declared"
    assert all(params.get(k, live=True) is None for k, *_ in T.TUNABLES), "every DET_V3_T_* must default to null"


def test_null_is_untouched_and_a_set_key_moves_one_field():
    objs = _classes()
    for st in ("segment", "corners", "verdict", "localize"):
        assert T.apply(st, objs[st]) is objs[st], f"{st}: null keys must return the same object"
        assert T.cpp_extra(st) == {}, f"{st}: null keys must add no dict key"
    params.override({"DET_V3_T_VER_SCORE_GATE": 0.9, "DET_V3_T_REF_MIN_CONTRAST": 30.0}, "test_v3_tune")
    try:
        v = T.apply("verdict", objs["verdict"])
        diff = {f.name for f in dataclasses.fields(v) if getattr(v, f.name) != getattr(objs["verdict"], f.name)}
        assert diff == {"score_gate"} and v.score_gate == 0.9, f"only score_gate should move, moved {diff}"
        assert T.cpp_extra("corners") == {"ref_min_contrast": 30.0}, T.cpp_extra("corners")
        import gate_v2_native as n
        c = n.config(np.eye(3), None, 960, 540)
        assert c["verdict"]["score_gate"] == 0.9 and c["corners"]["ref_min_contrast"] == 30.0
    finally:
        params.override({"DET_V3_T_VER_SCORE_GATE": None, "DET_V3_T_REF_MIN_CONTRAST": None}, "test_v3_tune")


def test_venue_colour_keys_reach_the_verdict_dict():
    """The venue colour fix (runs/course.yaml): the C++-only verdict keys are sent only when set."""
    import gate_v2_native as n
    c0 = n.config(np.eye(3), None, 960, 540)
    keys = ("ring_red_dom", "ring_red_frac_min", "ext_bg_red_dom")
    assert not any(k in c0["verdict"] for k in keys), "absent = as flown"
    params.override({"DET_V3_T_VER_RING_RED_DOM": 20.0, "DET_V3_T_VER_RING_RED_FRAC_MIN": 0.30}, "test_v3_tune")
    try:
        c = n.config(np.eye(3), None, 960, 540)
        assert c["verdict"]["ring_red_dom"] == 20.0 and c["verdict"]["ring_red_frac_min"] == 0.30, c["verdict"]
        assert "ext_bg_red_dom" not in c["verdict"], "the exterior test stays as flown unless its own key is set"
        assert {k: v for k, v in c["verdict"].items() if k not in keys} == c0["verdict"]
    finally:
        params.override({"DET_V3_T_VER_RING_RED_DOM": None, "DET_V3_T_VER_RING_RED_FRAC_MIN": None}, "test_v3_tune")


def test_relative_ring_bar_keys_reach_the_verdict_dict():
    """Brian's relative ring bar (f631e22): ring_red_rel / ring_red_rel_floor are sent only when set; null = as flown."""
    import gate_v2_native as n
    c0 = n.config(np.eye(3), None, 960, 540)
    keys = ("ring_red_rel", "ring_red_rel_floor")
    assert not any(k in c0["verdict"] for k in keys), "absent = as flown"
    params.override({"DET_V3_T_VER_RING_RED_REL": 0.26, "DET_V3_T_VER_RING_RED_REL_FLOOR": 8.0}, "test_v3_tune")
    try:
        c = n.config(np.eye(3), None, 960, 540)
        assert c["verdict"]["ring_red_rel"] == 0.26 and c["verdict"]["ring_red_rel_floor"] == 8.0, c["verdict"]
        assert {k: v for k, v in c["verdict"].items() if k not in keys} == c0["verdict"]
    finally:
        params.override({"DET_V3_T_VER_RING_RED_REL": None, "DET_V3_T_VER_RING_RED_REL_FLOOR": None}, "test_v3_tune")


if __name__ == "__main__":
    test_defaults_are_the_stages_own()
    test_null_is_untouched_and_a_set_key_moves_one_field()
    test_venue_colour_keys_reach_the_verdict_dict()
    test_relative_ring_bar_keys_reach_the_verdict_dict()
    print("PASS")
