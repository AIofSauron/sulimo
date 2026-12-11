"""test_rejected_models.py -- no tracked model file may be a rejected model (onboard/seqlib/launch_record.py REJECTED_MODELS), and a
launch that resolves one refuses to start. Hashes only *.onnx / *.engine / *.pt / *.pth / *.plan, so it stays fast.
Run: python3 tools/test_rejected_models.py"""
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from seqlib import launch_record as lr          # noqa: E402

EXT = (".onnx", ".engine", ".pt", ".pth", ".plan")


def test_no_tracked_rejected_file():
    r = subprocess.run(["git", "-C", REPO, "ls-files"], capture_output=True, text=True)
    if r.returncode == 0:
        files = r.stdout.splitlines()
    else:                                       # a git archive (no .git): every file is tracked
        files = [os.path.relpath(os.path.join(d, f), REPO) for d, _, fs in os.walk(REPO) for f in fs]
    bad = []
    for f in files:
        if f.endswith(EXT):
            h = lr.sha256_file(os.path.join(REPO, f))
            if h in lr.REJECTED_MODELS:
                bad.append(f"{f}: {lr.REJECTED_MODELS[h][0]}")
    assert not bad, "rejected model files are tracked: " + "; ".join(bad)


def test_check_rejected_refuses_a_rejected_hash():
    h = next(iter(lr.REJECTED_MODELS))
    try:
        lr.check_rejected({"model.main_net_engine": dict(value="/x.engine", source="t", sha256=h)})
    except RuntimeError as e:
        assert "REJECTED MODEL" in str(e) and "Neel 2026-11-17" in str(e)
    else:
        raise AssertionError("a rejected hash was accepted")
    lr.check_rejected({"model.main_net_engine": dict(value="/x.engine", source="t", sha256="0" * 64)})


def test_models_refuses_a_rejected_gsc_file():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "gsc.onnx")
        open(p, "wb").write(b"x")
        lr.REJECTED_MODELS[lr.sha256_file(p)] = ("test", "test reason", "2026-11-17")
        try:
            try:
                lr.models({}, d, gsc=dict(onnx=p, engine=p + ".engine"), gsc_on=True, gsc_cal=False)
            except RuntimeError as e:
                assert "test reason" in str(e)
            else:
                raise AssertionError("models() accepted a rejected file")
        finally:
            lr.REJECTED_MODELS.pop(lr.sha256_file(p), None)


def test_gsc_obsolete_naming():
    assert lr.gsc_obsolete("models/learned/gsc_e2l_640x384.onnx")
    assert lr.gsc_obsolete("models/learned/gsc_e2l_640x384.fp16.engine")
    assert not lr.gsc_obsolete(lr.GSC_DEFAULT_ONNX) and not lr.gsc_obsolete(lr.GSC_DEFAULT_ENGINE)


if __name__ == "__main__":
    n = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            v()
            n += 1
            print("ok", k)
    print(f"{n} passed")
