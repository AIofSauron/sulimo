"""The launch's check of every recorded model against the newest manifest (onboard/seqlib/launch_record.py manifest_warnings), and
tools/fetch_models.sh's `optional` rows and --verify-only. A mismatch or a file the manifest does not list WARNS (never refuses: a
REJECTED model is refused by check_rejected, test_rejected_models.py); an obsolete optional file that is absent is no problem.
Run: python3 tools/test_model_manifest.py"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from seqlib import launch_record as lr          # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make_repo(d, files, opt=()):
    os.makedirs(os.path.join(d, "tools", "models_manifests"))
    rows = ["# test manifest"]
    for rel, data in files.items():
        os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
        rows.append(f"{sha(data)}  {len(data)}  {os.path.basename(rel)}  {rel}" + ("  optional" if rel in opt else ""))
    open(os.path.join(d, "tools", "models_manifests", "models-2026-11-20.txt"), "w").write("\n".join(rows) + "\n")
    open(os.path.join(d, "tools", "models_manifests", "models-2026-01-01.txt"), "w").write("# an older one\n")
    return rows


def ent(d, rel):
    p = os.path.join(d, rel)
    return lr.file_entry(p, "test")


def test_matching_file_no_warning():
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, {"models/learned/a.onnx": b"aaa"})
        name, w = lr.manifest_warnings({"model.x": ent(d, "models/learned/a.onnx")}, d)
        assert name == "models-2026-11-20" and w == []          # the newest manifest, not the older one


def test_changed_file_warns_loudly():
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, {"models/learned/a.onnx": b"aaa"})
        open(os.path.join(d, "models/learned/a.onnx"), "wb").write(b"bbb")
        _, w = lr.manifest_warnings({"model.x": ent(d, "models/learned/a.onnx")}, d)
        assert len(w) == 1 and "differs from the manifest" in w[0]


def test_unlisted_file_warns_but_engines_and_other_trees_do_not():
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, {"models/learned/a.onnx": b"aaa"})
        for rel in ("models/learned/new.onnx", "models/learned/new.engine", "models/learned/new.engine.json", "tools/x/calib.json"):
            os.makedirs(os.path.dirname(os.path.join(d, rel)), exist_ok=True)
            open(os.path.join(d, rel), "wb").write(b"zzz")
        _, w = lr.manifest_warnings({f"model.{i}": ent(d, r) for i, r in enumerate(
            ("models/learned/new.onnx", "models/learned/new.engine", "models/learned/new.engine.json", "tools/x/calib.json"))}, d)
        assert len(w) == 1 and "new.onnx" in w[0] and "not in the manifest" in w[0]


def test_no_manifest_warns():
    with tempfile.TemporaryDirectory() as d:
        name, w = lr.manifest_warnings({}, d)
        assert name is None and w


def test_models_records_and_prints_the_manifest_check(capsys):
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, {"models/learned/gsc_e2l_640x384.qb_int8.onnx": b"g"})
        out = lr.models({}, d, gsc=dict(onnx="models/learned/gsc_e2l_640x384.qb_int8.onnx", engine="models/learned/x.engine"), gsc_on=True, gsc_cal=False)
        assert out["model_manifest"]["value"].startswith("manifest models-2026-11-20: all recorded models match"), out["model_manifest"]


def test_older_manifest_match():
    with tempfile.TemporaryDirectory() as d:
        make_repo(d, {"models/learned/a.onnx": b"aaa"})
        old = os.path.join(d, "tools", "models_manifests", "models-2026-01-01.txt")
        open(old, "w").write(f"{sha(b'old')}  3  a.onnx  models/learned/a.onnx\n")
        assert lr.older_manifest_match(d, "models/learned/a.onnx", sha(b"old")) == "models-2026-01-01"
        assert lr.older_manifest_match(d, "models/learned/a.onnx", sha(b"aaa")) is None      # the newest's own is not "older"
        assert lr.older_manifest_match(d, "models/learned/a.onnx", sha(b"nobody")) is None
        assert lr.older_manifest_match(d, "models/learned/b.onnx", sha(b"old")) is None


def have_bash():
    return shutil.which("bash") is not None and os.name != "nt"


def fetch(*a):
    return subprocess.run(["bash", os.path.join(REPO, "tools", "fetch_models.sh"), *a], capture_output=True, text=True)


def test_fetch_optional_absent_is_a_warning_and_verify_only(tmp_path=None):
    if not have_bash():
        return
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "tools"))
        shutil.copy(os.path.join(REPO, "tools", "fetch_models.sh"), os.path.join(d, "tools", "fetch_models.sh"))
        make_repo(d, {"models/learned/a.onnx": b"aaa", "models/learned/old.onnx": b"old"}, opt=("models/learned/old.onnx",))
        src = os.path.join(d, "dl")
        os.makedirs(src)
        open(os.path.join(src, "a.onnx"), "wb").write(b"aaa")                  # old.onnx is not in the folder
        run = lambda *a: subprocess.run(["bash", os.path.join(d, "tools", "fetch_models.sh"), *a], capture_output=True, text=True)  # noqa: E731
        r = run("--from", src)
        assert r.returncode == 0 and "WARN" in r.stdout and "old.onnx" in r.stdout, r.stdout + r.stderr
        assert os.path.isfile(os.path.join(d, "models/learned/a.onnx")) and not os.path.exists(os.path.join(d, "models/learned/old.onnx"))
        r = run("--verify-only")
        assert r.returncode == 0 and "WARN" in r.stdout and "every required file matches" in r.stdout, r.stdout + r.stderr
        open(os.path.join(d, "models/learned/a.onnx"), "wb").write(b"changed")
        r = run("--verify-only")
        assert r.returncode == 1 and "SHA256" in r.stderr, r.stdout + r.stderr


def test_fetch_default_installs_from_in_repo_folder_and_skips_drive_only_videos():
    if not have_bash():
        return
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "tools"))
        shutil.copy(os.path.join(REPO, "tools", "fetch_models.sh"), os.path.join(d, "tools", "fetch_models.sh"))
        make_repo(d, {"models/learned/a.onnx": b"aaa", "models/probe/clip.mkv": b"video"})
        src = os.path.join(d, "ml_detector_models", "sub")
        os.makedirs(src)
        open(os.path.join(src, "a.onnx"), "wb").write(b"aaa")                  # the .mkv is Drive only, not in the in-repo folder
        run = lambda *a: subprocess.run(["bash", os.path.join(d, "tools", "fetch_models.sh"), *a], capture_output=True, text=True)  # noqa: E731
        r = run()
        assert r.returncode == 0 and "SKIP" in r.stdout and "--url" in r.stdout, r.stdout + r.stderr
        assert os.path.isfile(os.path.join(d, "models/learned/a.onnx"))
        r = run("--verify-only")
        assert r.returncode == 0 and "WARN" in r.stdout, r.stdout + r.stderr
        open(os.path.join(src, "a.onnx"), "wb").write(b"bad")                  # a wrong hash in the in-repo folder still fails loudly
        os.remove(os.path.join(d, "models/learned/a.onnx"))
        r = run()
        assert r.returncode == 1 and "SHA256" in r.stderr or "SIZE" in r.stderr, r.stdout + r.stderr
        assert not os.path.exists(os.path.join(d, "models/learned/a.onnx"))


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
