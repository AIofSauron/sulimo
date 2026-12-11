"""DET_V3_CHROMA_SAME_BLOB_IOU: the chroma arm's same-blob test is its own constant (0.5), not MERGE_IOU.

Tied to MERGE_IOU, the stage-2 key MERGE_IOU 0.6 let a chroma row out on the drone's own nose at the pad
(0128 frame 8: flown (0,489,927,540) vs chroma (0,442,932,540), IoU 0.52). Both halves are checked with
MERGE_IOU at 0.6: the Python mirror (_v2_cap) and the publish config handed to the C++ (publish_v2.hpp
PublishConfig::chroma_same_blob_iou).
"""
import types

import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:
    params.override({"AIGP_DRONE": "gollum"}, "test: test_chroma_same_blob")

import numpy as np                                    # noqa: E402

import gate_detector as gd                            # noqa: E402

FLOWN = (0.0, 489.0, 927.0, 540.0)
CHROMA = (0.0, 442.0, 932.0, 540.0)


def ob(box, tag=None):
    cand = types.SimpleNamespace(trace=[tag] if tag else [])
    return types.SimpleNamespace(bbox_used=box, _v2_gc=types.SimpleNamespace(cand=cand), method="v2",
                                 range_trusted=False, normal_body_xyz=None)


def test_default_and_iou():
    assert params.default("DET_V3_CHROMA_SAME_BLOB_IOU") == 0.5
    iou = gd._bbox_iou(FLOWN, CHROMA)
    assert 0.5 < iou < 0.6, iou                        # measured 0.52: inside the window the two values disagree on


def test_python_mirror_ignores_merge_iou(monkeypatch):
    monkeypatch.setattr(gd, "MERGE_IOU", 0.6)
    flown, ch = ob(FLOWN), ob(CHROMA, gd._V3_CHROMA_TAG)
    out = gd.GateDetector._v2_cap(types.SimpleNamespace(), [flown, ch])
    assert out == [flown], "the chroma row went out: its same-blob test followed MERGE_IOU 0.6"


def test_publish_cfg_carries_its_own_iou(monkeypatch):
    import gate_native as gn
    monkeypatch.setattr(gd, "MERGE_IOU", 0.6)
    fake = types.SimpleNamespace(reliable_range_m=80.0)
    cls = gn._make_class(gd.GateDetector)
    cfg = cls._publish_cfg(fake)
    assert cfg["merge_iou"] == 0.6 and cfg["chroma_same_blob_iou"] == 0.5, cfg


def test_per_blob_rule_ignores_merge_iou(monkeypatch):
    """The V1pV2 per-blob rule (_merge_v2_into): a chroma v2 row the size of the drone's nose, not range-trusted,
    over a classical bearing-only row at IoU 0.52 is the SAME blob and is dropped, even at MERGE_IOU 0.6."""
    monkeypatch.setattr(gd, "MERGE_IOU", 0.6)
    classical = types.SimpleNamespace(bbox_used=FLOWN, range_trusted=False, area_px=1.0)
    ch = ob(CHROMA, gd._V3_CHROMA_TAG)
    ch.area_px = 2.0
    det = types.SimpleNamespace(_v2_published=lambda img: [ch], _stacked_pair_demote=lambda all_, first: first)
    out = gd.GateDetector._merge_v2_into(det, [classical], None)
    assert out == [classical], "the chroma row joined: the per-blob rule followed MERGE_IOU 0.6"


def test_frame_cfg_carries_its_own_iou(monkeypatch):
    """Both C++ configs carry DET_V3_CHROMA_SAME_BLOB_IOU: the v2 publish's (NativeGateDetector._publish_cfg, in
    _make_class) and the frame's (gate_native.frame_config since it became the one copy the worker and the ROS
    node's FrameDriver share -- this test still looked for both in _make_class and failed from then on)."""
    import inspect
    import types
    import gate_native as gn
    src = inspect.getsource(gn._make_class)
    assert src.count("chroma_same_blob_iou=float(gd.V3_CHROMA_SAME_BLOB_IOU)") == 1, "the publish config"
    det = types.SimpleNamespace(near_clip_min_area_px=1.0, max_range_m=18.0)
    monkeypatch.setattr(gd, "V3_CHROMA_SAME_BLOB_IOU", 0.37)
    monkeypatch.setattr(gd, "MERGE_IOU", 0.6)
    cfg = gn.frame_config(det, gd)
    assert (cfg["chroma_same_blob_iou"], cfg["merge_iou"]) == (0.37, 0.6), \
        "the frame config: want the module's (0.37, 0.6), got %r" % ((cfg["chroma_same_blob_iou"], cfg["merge_iou"]),)
