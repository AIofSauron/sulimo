"""preflight_day_one never FAILs for being out of date: a model file that matches an OLDER manifest is a WARN (run git pull +
tools/fetch_models.sh + rebuild engines); an unknown (matches no manifest) or rejected file still FAILs; the Drive-only probe/timing
*.mkv videos absent after the in-repo fetch are a WARN (SKIP on a laptop) with the --rclone fix, not a FAIL.

    python3 tools/test_preflight_warn_only.py        (or: python -m pytest -q tools/test_preflight_warn_only.py)
"""
import argparse
import hashlib
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "onboard"))
import preflight_day_one as pf  # noqa: E402


class _Rep:
    def __init__(self):
        self.rows = {}
        self.fix = {}
        self.standin_note = ""

    def add(self, name, status, detail, fix=None, data=None):
        self.rows[name] = status
        self.fix[name] = fix


def sha(b):
    return hashlib.sha256(b).hexdigest()


def _repo(d, current, older):
    md = os.path.join(d, "tools", "models_manifests")
    os.makedirs(md)
    rel = "models/learned/g.onnx"
    open(os.path.join(md, "models-2026-12-08.txt"), "w").write(f"{sha(current)}  {len(current)}  g.onnx  {rel}\n")
    open(os.path.join(md, "models-2026-12-06.txt"), "w").write(f"{sha(older)}  {len(older)}  g.onnx  {rel}\n")
    os.makedirs(os.path.join(d, "models", "learned"))
    return os.path.join(d, rel)


def _models(data):
    with tempfile.TemporaryDirectory() as d:
        p = _repo(d, b"new-weights", b"old-weights-x")
        open(p, "wb").write(data)
        real, pf.REPO = pf.REPO, d
        try:
            rep = _Rep()
            pf.check_models(rep, argparse.Namespace())
            return rep.rows["models"]
        finally:
            pf.REPO = real


def test_models_current_older_unknown():
    assert _models(b"new-weights") == pf.PASS
    assert _models(b"old-weights-x") == pf.WARN        # same size as neither check needs: matches the older manifest
    assert _models(b"old-weights") == pf.FAIL          # matches no manifest at all


def test_missing_video_is_warn_not_fail():
    with tempfile.TemporaryDirectory() as d:
        ex = os.path.join(d, "models", "probe", "day_one_0200")
        os.makedirs(ex)
        open(os.path.join(ex, "flight.aigplog"), "wb").write(b"x")       # the excerpt's log is in git; its camera.mkv is not
        setup = os.path.join(d, "setup.bash")
        open(setup, "w").write("")
        real, pf.REPO = pf.REPO, d
        real_find, pf.find_setup = pf.find_setup, lambda a: True
        real_jet, pf.on_jetson = pf.on_jetson, lambda: True
        try:
            rep = _Rep()
            pf._check_replay(rep, argparse.Namespace(skip_replay=False, ros_setup=setup, ws_setup=None, laptop=False, detector_mode="ml_gsc"))
            assert rep.rows and set(rep.rows.values()) == {pf.WARN}
            assert all("tools/fetch_models.sh --url" in f for f in rep.fix.values())
            open(os.path.join(ex, "camera.mkv"), "wb").write(b"x")        # excerpt present, probe clip absent: still a WARN
            rep = _Rep()
            pf._check_replay(rep, argparse.Namespace(skip_replay=False, ros_setup=setup, ws_setup=None, laptop=False, detector_mode="ml_gsc"))
            assert set(rep.rows.values()) == {pf.WARN}
        finally:
            pf.REPO, pf.find_setup, pf.on_jetson = real, real_find, real_jet


if __name__ == "__main__":
    test_models_current_older_unknown()
    test_missing_video_is_warn_not_fail()
    print("ok")
