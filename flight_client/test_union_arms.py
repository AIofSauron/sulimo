"""DET_V3_UNION_ARMS: the parsing, the segment dict it sends, and the final dedup in observe_all.

  1. Off is off: the default "" sends no union key in the segment dict (the dict is what it was), and
     union_dedup returns a list with no union row in it unchanged (the same object).
  2. The arm string: "K=V,K=V&K=V" -> arms of (key, field, value); a non-segment or unknown key
     raises at construction.
  3. Each arm's segment dict is the flown dict with ONLY the moved field changed.
  4. union_dedup keeps every V1pV2 row in place; drops a union row with IoU > 0.3 against one, or
     whose centre is inside one; keeps a disjoint one; caps at DET_V3_UNION_MAX_CANDIDATES, largest
     first.
"""
import types

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_union_arms")

import pytest                                         # noqa: E402

import gate_detector as gd                            # noqa: E402
import gate_v2_native as v2n                          # noqa: E402

TAG = gd._V3_UNION_TAG


def ob(box, union=False):
    cand = types.SimpleNamespace(trace=[TAG] if union else [])
    return types.SimpleNamespace(bbox_used=box, _v2_gc=types.SimpleNamespace(cand=cand))


def test_off_is_off():
    assert params.default("DET_V3_UNION_ARMS") == ""
    assert v2n.union_arms() == []
    seg_cfg = v2n._defaults()[0]
    assert v2n._union_segment(seg_cfg, {}) == {}
    obs = [ob((0, 0, 10, 10)), ob((20, 20, 30, 30))]
    assert gd.union_dedup(obs) is obs


def test_parse_and_segment_dict(monkeypatch):
    monkeypatch.setattr(params, "get", lambda k, live=False, derived=None: {
        "DET_V3_UNION_ARMS": "DET_V3_T_SEG_HYST_MIN_R=96,DET_V3_T_SEG_OPENING_MIN_FRAC=0.06&DET_V3_T_SEG_BAND_TOL=0.3",
        "DET_V3_UNION_MAX_CANDIDATES": 3, "DET_V3_UNION_GATE_W_PX": 4.5, "DET_V3_UNION_GATE_NOCAND_EVERY": 2}.get(k))
    arms = v2n.union_arms()
    assert arms == [(("DET_V3_T_SEG_HYST_MIN_R", "hyst_min_r", 96),),
                    (("DET_V3_T_SEG_OPENING_MIN_FRAC", "opening_min_frac", 0.06),
                     ("DET_V3_T_SEG_BAND_TOL", "band_tol", 0.3))], arms
    seg_cfg = v2n._defaults()[0]
    flown = dict(v2n._fields(seg_cfg, v2n._SEG_FIELDS, "x"), stacked_pair_split=True, chroma_shade=True)
    u = v2n._union_segment(seg_cfg, flown)
    assert u["union_n"] == 2 and u["union_max_candidates"] == 3
    assert u["union_gate_w_px"] == 4.5 and u["union_gate_nocand_every"] == 2
    for i, moved in ((0, {"hyst_min_r": 96}), (1, {"opening_min_frac": 0.06, "band_tol": 0.3})):
        a = u["union_%d" % i]
        diff = {k: a[k] for k in a if a[k] != flown.get(k)}
        assert diff == moved, (i, diff)
        assert "chroma_shade" not in a                      # an arm never carries the chroma arm
        assert a["stacked_pair_split"] is True              # the flown C++-only keys ride along


@pytest.mark.parametrize("bad", ["DET_V3_T_COR_LINE_EPS_PX=2", "DET_V3_T_MASK_CHROMA_MIN=0.3", "NOPE=1", "DET_V3_T_SEG_HYST_MIN_R"])
def test_refuses(monkeypatch, bad):
    monkeypatch.setattr(params, "get", lambda k, live=False, derived=None: {"DET_V3_UNION_ARMS": bad}.get(k))
    with pytest.raises(params.ParamError):
        v2n.union_arms()


def test_dedup(monkeypatch):
    monkeypatch.setattr(gd, "DET_V3_UNION_MAX_CANDIDATES", 2)
    a = ob((100, 100, 200, 200))
    keep_far = ob((400, 100, 480, 180), True)            # disjoint: kept
    iou_hi = ob((90, 90, 330, 210), True)                # IoU 0.35 > 0.3, centre (210, 150) outside a: dropped
    centre_in = ob((150, 150, 400, 400), True)           # IoU 0.04, centre (275, 275) outside a: kept
    centre_in2 = ob((60, 60, 300, 300), True)            # IoU 0.17 <= 0.3, centre (180, 180) inside a: dropped
    small = ob((600, 100, 620, 120), True)               # disjoint, smallest: cut by the cap of 2
    mid = ob((700, 100, 760, 160), True)                 # disjoint
    obs = [a, keep_far, iou_hi, centre_in, centre_in2, small, mid]
    out = gd.union_dedup(obs)
    assert out[0] is a                                   # the V1pV2 row, in place
    kept = [o for o in out[1:]]
    # the survivors by area: centre_in 62500, keep_far 6400, mid 3600, small 400 -> the cap keeps 2
    assert kept == [keep_far, centre_in], [o.bbox_used for o in kept]
