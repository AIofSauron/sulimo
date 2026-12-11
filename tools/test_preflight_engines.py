"""preflight_day_one's engine check follows the detector mode: v3_gsc and v1pv2_gsc check the GSC engine only (no ML main net), ml_gsc both,
ml the main net's only, v3 neither.

    python3 tools/test_preflight_engines.py        (or: python -m pytest -q tools/test_preflight_engines.py)
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preflight_day_one as pf  # noqa: E402


class _Rep:
    def __init__(self):
        self.rows = {}

    def add(self, name, status, detail, fix=None, data=None):
        self.rows[name] = status


def _rows(mode):
    rep = _Rep()
    # laptop dry mode: a wanted engine that is not in the checkout is a WARN, an unwanted one a SKIP; the check never touches a GPU then
    pf.check_engines(rep, argparse.Namespace(detector_mode=mode, laptop=True, trt_root=None))
    return rep.rows


def test_engine_check_follows_mode():
    real, pf.REPO = pf.REPO, tempfile.mkdtemp()   # an empty checkout: no engine is there, whatever was built in this one
    try:
        assert _rows("v3_gsc") == {"engine: main net": pf.SKIP, "engine: GSC": pf.WARN}
        assert _rows("ml_gsc") == {"engine: main net": pf.WARN, "engine: GSC": pf.WARN}
        assert _rows("v3") == {"engine: main net": pf.SKIP, "engine: GSC": pf.SKIP}
        assert _rows("ml") == {"engine: main net": pf.WARN, "engine: GSC": pf.SKIP}           # the main net alone (2026-12-06)
        assert _rows("v1pv2_gsc") == {"engine: main net": pf.SKIP, "engine: GSC": pf.WARN}    # V1pV2 + GSC (2026-12-06)
    finally:
        pf.REPO = real


def test_main_net_engine_must_be_the_installed_stage_d_build():
    """a main-net engine whose sidecar names another decoder, another ONNX or no .dcc beside it FAILS (before any TensorRT check)"""
    import json
    real, pf.REPO = pf.REPO, tempfile.mkdtemp()
    try:
        eng = os.path.join(pf.REPO, pf.MAIN_ENGINE)
        os.makedirs(os.path.dirname(eng))
        open(os.path.join(pf.REPO, pf.MAIN_ONNX), "wb").write(b"onnx")
        open(eng, "wb").write(b"engine")
        from seqlib import launch_record as lr
        sc = dict(sha256=lr.sha256_file(eng), decoder="rtmo_head", onnx_sha256=lr.sha256_file(os.path.join(pf.REPO, pf.MAIN_ONNX)))
        json.dump(sc, open(eng + ".json", "w"))
        rep = _Rep()
        rep.add = lambda name, status, detail, fix=None, data=None: rep.rows.__setitem__(name, (status, detail))
        pf.check_engines(rep, argparse.Namespace(detector_mode="ml_gsc", laptop=True, trt_root=None))
        st, detail = rep.rows["engine: main net"]
        assert st == pf.FAIL and "decoder" in detail and ".dcc" in detail, detail
    finally:
        pf.REPO = real


def test_mode_map_covers_every_mode():
    assert set(pf.ENGINES_FOR_MODE) == set(pf.MODE_NODES)
    assert pf.DEFAULT_DETECTOR_MODE == "ml_gsc"                                  # Neel 2026-11-23: "ML GSC not v3"
    assert pf.ENGINES_FOR_MODE[pf.DEFAULT_DETECTOR_MODE] == ("main net", "GSC")   # the default checks both engines


def test_trt_version_compares_major_minor_patch():
    # the sidecar's three parts (trtexec's log) against a module's three or four (audit 2026-12-05 finding 3)
    assert pf.trt_release("10.3.0") == pf.trt_release("10.3.0.30") == (10, 3, 0)
    assert pf.trt_release("8.5.2.2") == (8, 5, 2)
    assert pf.trt_release("10.3.0") != pf.trt_release("10.3.1")
    assert pf.trt_release("10.30.0") != pf.trt_release("10.3.0")
    assert pf.trt_release(None) is None and pf.trt_release("unknown") is None


if __name__ == "__main__":
    test_trt_version_compares_major_minor_patch()
    test_mode_map_covers_every_mode()
    test_engine_check_follows_mode()
    test_main_net_engine_must_be_the_installed_stage_d_build()
    print("test_preflight_engines: ok")
