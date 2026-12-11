"""gate_v2_native._fields: the Python configs and gate_v2_core.hpp must agree on the
threshold DEFAULTS, not only on the field NAMES.

Why this file exists. Until 2026-09-20 `_fields` asserted that the Python dataclass and the
C++ struct carried the same field names and never that they carried the same values. Gollum
flew seven runs on 2026-09-19 with a 3.0 px `trusted_reproj_px` in the C++ under a
gate_detector.py from a commit line that had 2.0 -- a MIXED tree, from two half-landed
pushes (FIELD_TRAPS 1 and 5) -- and nothing said so. The logs are impossible at every
commit in the repository, so the flights cannot be attributed to any revision we have:
tools/replay/reports/v2_flights_2026-09-19/board_vs_checkout.md H0.

What this does NOT cover, and what does: a STALE .so built from a different header. The
compiled defaults are not exported by the module, so the comparison is against the header
in the same tree. The .so's own sha256 and mtime in every run's meta.json
(onboard/start_sequence.provenance) is the mechanism for that half.
"""
import os

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_v2_native_defaults")

import pytest                                         # noqa: E402

gvn = pytest.importorskip("gate_v2_native")


def test_the_header_parses_into_the_four_config_structs():
    hpp = gvn._hpp_defaults()
    for struct in ("SegmentConfig", "CornerConfig", "VerdictConfig", "LocalizeConfig"):
        assert hpp.get(struct), struct
    # a scalar, a bool and the threshold that actually diverged
    assert hpp["CornerConfig"]["trusted_reproj_px"] == 4.0      # 3.0 until 2026-09-20 pm
    assert hpp["CornerConfig"]["refine"] is True
    assert hpp["LocalizeConfig"]["size_agree_frac"] == 0.25


def test_this_tree_agrees_with_itself():
    v = gvn.defaults_checked()
    assert v.startswith("ok: "), v
    assert int(v.split()[1]) > 50, v


def test_a_divergent_threshold_is_a_hard_error():
    """The 3.0-under-2.0 case, in both directions."""
    hpp = gvn._hpp_defaults()
    hpp["CornerConfig"] = dict(hpp["CornerConfig"], trusted_reproj_px=2.0)
    with pytest.raises(NotImplementedError) as e:
        gvn._check_defaults(hpp)
    assert "CornerConfig.trusted_reproj_px" in str(e.value)
    assert "python 4" in str(e.value) and "C++ 2" in str(e.value), str(e.value)   # 4.0 since 2026-09-20 pm


def test_a_divergent_bool_is_a_hard_error():
    hpp = gvn._hpp_defaults()
    hpp["CornerConfig"] = dict(hpp["CornerConfig"], refine=False)
    with pytest.raises(NotImplementedError):
        gvn._check_defaults(hpp)


def test_an_environment_knob_is_not_a_divergence():
    """LOC_MAX_RANGE_M is a runtime knob; config() passes the live value to the C++ either
    way, so only the DEFAULTS could ever be out of step and that is not a mixed tree."""
    hpp = gvn._hpp_defaults()
    hpp["LocalizeConfig"] = dict(hpp["LocalizeConfig"], range_max_m=999.0)
    assert gvn._check_defaults(hpp).startswith("ok: ")


def test_defaults_checked_never_raises():
    """It is read by a console banner; a banner may report a fault, not become one."""
    hpp = gvn._hpp_defaults()
    hpp["VerdictConfig"] = dict(hpp["VerdictConfig"], score_gate=0.123)
    v = gvn.defaults_checked(hpp)
    assert v.startswith("MISMATCH:") and "score_gate" in v, v


def test_the_localize_window_is_the_flight_path_s_far_bound():
    """LOC_MAX_RANGE_M's default IS gate_detector.FAR_PUBLISH_MAX_RANGE_M, and it is 18 m (20 until 2026-09-21).

    One number, read from one place, so the acceptance filter and the publish path cannot
    come to disagree about the same gate.  The 80 m of earlier on 2026-09-20 -- the
    classical path's own RELIABLE_RANGE_M, adopted on the drop-in bar -- was reversed when
    it was measured on 0134: `V1pV2` published 39 range-trusted fits at 31-76 m off
    blobs 25-57 px across, where the apparent side cannot carry a metric range.  Past the
    bound a sighting still goes out; it goes out as a BEARING.

    RELIABLE_RANGE_M itself is deliberately NOT this number any more: it is v1's own
    statement about its own fits and `--gate-detector classical` still runs on it.
    """
    import importlib
    import gate_detector as gd
    glf = importlib.import_module("gate_localize_filter_v2")
    assert params.default("LOC_MAX_RANGE_M") == 18.0, params.default("LOC_MAX_RANGE_M")
    try:
        glf = importlib.reload(glf)
        gd = importlib.reload(gd)
        assert glf.LOC_MAX_RANGE_M == params.get("LOC_MAX_RANGE_M", live=True), glf.LOC_MAX_RANGE_M
        assert glf.LocalizeConfig().range_max_m == 18.0
        assert gd.FAR_PUBLISH_MAX_RANGE_M == glf.LOC_MAX_RANGE_M, (
            "the publish bound (%.1f m) and the v2 localize window (%.1f m) have drifted "
            "apart" % (gd.FAR_PUBLISH_MAX_RANGE_M, glf.LOC_MAX_RANGE_M))
        assert gd.RELIABLE_RANGE_M == 80.0      # v1's own bound, untouched
    finally:
        importlib.reload(glf)
        importlib.reload(gd)
