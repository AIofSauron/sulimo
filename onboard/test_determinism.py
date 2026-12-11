#!/usr/bin/env python3
"""No silent defaults: the drone, the FC dump, the launch record and the scenario's run are named or refused (2026-11-17).

    python3 -s -m pytest onboard/test_determinism.py
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ("flight_client", "onboard", "onboard/msp", "tools"):
    sys.path.insert(0, os.path.join(REPO, _p))

import drone_identity as di                      # noqa: E402
from seqlib import launch_keys, launch_record as lr    # noqa: E402
from seqlib.link import FcDumpError, resolve_fc_dump   # noqa: E402


def test_no_drone_is_an_error_naming_both_sources(tmp_path):
    with pytest.raises(di.DroneNotNamed) as e:
        di.resolve(path=str(tmp_path / "none"))
    assert "AIGP_DRONE" in str(e.value) and str(tmp_path / "none") in str(e.value)
    f = tmp_path / "name"
    f.write_text("  \n")
    assert di.lookup(path=str(f)) == (None, None)        # an empty file names nobody
    f.write_text("Gollum\n")
    assert di.resolve(path=str(f)) == ("gollum", "file " + str(f))
    assert di.resolve("frodo", path=str(f))[0] == "frodo"


def test_a_missing_calibration_is_an_error(tmp_path):
    with pytest.raises(di.CalibrationMissing):
        di.calibration_path("nobody", str(tmp_path))
    assert di.calibration_path("gollum").endswith("camera_intrinsics.json")
    assert len(di.sha256(di.calibration_path("gollum"))) == 64


def _dump(root, drone, folder):
    d = root / drone / folder
    d.mkdir(parents=True)
    (d / "dump_all.txt").write_text("set msp_override_channels_mask = 15\n")
    return str(d / "dump_all.txt")


def test_fc_dump_named_or_unique(tmp_path):
    assert resolve_fc_dump("gollum", config_dir=str(tmp_path)) == (None, None)
    a = _dump(tmp_path, "gollum", "2026-01-01_1_a")
    assert resolve_fc_dump("gollum", config_dir=str(tmp_path))[0] == a       # the only one
    b = _dump(tmp_path, "gollum", "2026-01-02_1_b")
    with pytest.raises(FcDumpError) as e:                                              # two, none named: refused, listed
        resolve_fc_dump("gollum", config_dir=str(tmp_path))
    assert a in str(e.value) and b in str(e.value)
    assert resolve_fc_dump("gollum", "2026-01-01_1_a", config_dir=str(tmp_path))[0] == a   # a folder name
    assert resolve_fc_dump("gollum", b, config_dir=str(tmp_path))[0] == b                  # a path
    with pytest.raises(FcDumpError):
        resolve_fc_dump("gollum", "nope", config_dir=str(tmp_path))


def test_acc_lag_needs_the_dump_it_was_measured_for(tmp_path):
    """ESKF15_ACC_LAG_S > 0 is refused unless the FC dump sets acc_lpf_hz 10 (2026-12-06: the lead on an FC at acc_lpf_hz 100 lost
    the estimate on 0135's replay); no lead, or no dump, is not refused. The drones' own dump sets 10."""
    from seqlib.link import ACC_LAG_LPF_HZ, acc_lag_problem, dump_acc_lpf_hz
    d = tmp_path / "dump_all.txt"
    d.write_text("set acc_lpf_hz = 100\nset msp_override_channels_mask = 15\n")
    assert dump_acc_lpf_hz(str(d)) == 100
    assert "acc_lpf_hz 100" in acc_lag_problem(str(d), 0.013)
    assert acc_lag_problem(str(d), 0.0) is None and acc_lag_problem(str(d), None) is None
    assert acc_lag_problem(None, 0.013) is None
    d.write_text("set msp_override_channels_mask = 15\n")
    assert "no `set acc_lpf_hz`" in acc_lag_problem(str(d), 0.013)
    d.write_text(f"set acc_lpf_hz = {ACC_LAG_LPF_HZ}\n")
    assert acc_lag_problem(str(d), 0.013) is None
    gollum, _ = resolve_fc_dump("gollum", "2026-09-22_1_acclpf10")
    assert dump_acc_lpf_hz(gollum) == ACC_LAG_LPF_HZ and acc_lag_problem(gollum, 0.013) is None


def test_fc_dump_is_a_launch_key():
    assert launch_keys.check_section("x.yaml", {"fc_dump": "2026-09-22_1_acclpf10"}) == {"fc_dump": "2026-09-22_1_acclpf10"}


def test_launch_record_models_and_merge(tmp_path):
    eng = tmp_path / "m.top64.engine"
    eng.write_bytes(b"abc")
    (tmp_path / "m.top64.engine.json").write_text("{}")
    bundle = {"vision": {"detector": {"net": {"engine": "m.onnx", "backend": "ort"}}}}
    rec = lr.models(bundle, str(tmp_path), learned=True)
    e = rec["model.main_net_engine"]
    assert e["value"] == str(eng) and len(e["sha256"]) == 64 and "missing" not in e
    assert lr.models(bundle, str(tmp_path), learned=True, net_engine="/nope.engine")["model.main_net_engine"]["missing"]
    merged = lr.merge({"drone": {"value": "g", "source": "file"}, "fc_dump": {"value": "p", "source": "x"}},
                      {"fc_dump": {"value": "", "source": "launch default"}, "probe": {"value": "true", "source": "command line"}})
    assert merged["fc_dump"]["value"] == "p" and merged["fc_dump"]["source"] == "x" and merged["probe"]["value"] == "true"


def test_launch_record_top_k_onnx_stage_d(tmp_path):
    """the recommended main net (2026-11-23) is a top-64 ONNX: its engine is X.engine (not X.top64.engine), the record names its decoder
    and the .dcc, and a net_topk other than 64 is refused (the full graph it needed is obsolete), as ml_setup.hpp engine_path does"""
    import json
    (tmp_path / "n.top64.dcccpu.onnx").write_bytes(b"onnx")
    (tmp_path / "n.top64.dcccpu.onnx.json").write_text(json.dumps({"topk": 64, "decoder": "rtmo_dcc_cpu"}))
    eng = tmp_path / "n.top64.dcccpu.engine"
    eng.write_bytes(b"engine")
    (tmp_path / "n.top64.dcccpu.engine.dcc").write_bytes(b"dcc")
    (tmp_path / "n.top64.dcccpu.engine.json").write_text(json.dumps({"topk": 64, "decoder": "rtmo_dcc_cpu", "trt_version": "10.3.0"}))
    bundle = {"vision": {"detector": {"net": {"engine": "n.top64.dcccpu.onnx", "backend": "ort", "decode": "rtmo_dcc_cpu"}}}}
    rec = lr.models(bundle, str(tmp_path), learned=True)
    assert rec["model.main_net_engine"]["value"] == str(eng) and "missing" not in rec["model.main_net_engine"]
    assert rec["model.main_net_decoder"]["value"] == "rtmo_dcc_cpu"
    assert rec["model.main_net_dcc"]["value"] == str(tmp_path / "n.top64.dcccpu.engine.dcc") and "missing" not in rec["model.main_net_dcc"]
    assert rec["model.main_net_engine"]["build"]["decoder"] == "rtmo_dcc_cpu"
    for k in ("0", "128"):
        with pytest.raises(RuntimeError, match="OBSOLETE"):
            lr.models(bundle, str(tmp_path), learned=True, net_topk=k)
    assert lr.models(bundle, str(tmp_path), learned=True, net_topk="64")["model.main_net_engine"]["value"] == str(eng)


def test_scenario_names_its_run(tmp_path):
    import scenario
    runs = tmp_path / "runs"
    assert scenario.run_made(str(runs)) is None
    for n in ("0001_auto", "0002_auto"):
        (runs / n).mkdir(parents=True)
        (runs / n / "events.txt").write_text("x")
    log = tmp_path / "launch.log"
    log.write_text("logging_started /x/runs/0002_auto: pre-roll")
    assert scenario.run_made(str(runs), str(log)).endswith("0002_auto")


def test_code_record_names_the_commit_and_the_uncommitted_edits(tmp_path):
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"] + list(a), check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    (tmp_path / "a.txt").write_text("one\n")
    git("add", "a.txt")
    git("commit", "-q", "-m", "x")
    clean = lr.code_record(str(tmp_path))
    assert len(clean["head"]) == 40 and clean["dirty"] is False and clean["diff_sha256"] is None and clean["error"] is None
    (tmp_path / "a.txt").write_text("two\n")
    (tmp_path / "b.txt").write_text("new\n")
    dirty = lr.code_record(str(tmp_path))
    assert dirty["dirty"] and dirty["changed_files"] == ["a.txt"] and dirty["untracked"] == ["b.txt"] and len(dirty["diff_sha256"]) == 64
    assert lr.code_record(str(tmp_path))["diff_sha256"] == dirty["diff_sha256"]           # the same edits, the same hash
    assert lr.code_record(str(tmp_path / "nope"))["error"]                                # never a silent blank


def test_engine_build_and_binaries_are_recorded(tmp_path):
    import json
    eng = tmp_path / "m.engine"
    eng.write_bytes(b"abc")
    assert lr.engine_build(str(eng)) is None
    (tmp_path / "m.engine.json").write_text(json.dumps({"sha256": lr.sha256_file(str(eng)), "trt_version": "10.3.0", "device": "Orin", "precision": "int8"}))
    b = lr.engine_build(str(eng))
    assert b["trt_version"] == "10.3.0" and b["device"] == "Orin" and b["sidecar_sha256_matches"] is True
    eng.write_bytes(b"abdef")
    assert lr.engine_build(str(eng))["sidecar_sha256_matches"] is False
    rec = lr.models({"vision": {"detector": {"net": {"engine": "m.onnx", "backend": "trt"}}}}, str(tmp_path), learned=True, net_engine=str(eng))
    assert rec["model.main_net_engine"]["build"]["trt_version"] == "10.3.0"
    exe = tmp_path / "lib" / "node"
    exe.parent.mkdir()
    exe.write_bytes(b"x")
    exe.chmod(0o755)
    (exe.parent / "data.txt").write_text("not an executable")
    (exe.parent / "data.txt").chmod(0o644)
    assert list(lr.binaries(str(exe.parent))) == ["node"]


def test_a_board_without_git_gets_its_revision_from_the_push_stamp(tmp_path):
    import json
    import subprocess
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import code_revision
    laptop, board = tmp_path / "laptop", tmp_path / "board"
    laptop.mkdir()
    board.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(laptop), "-c", "user.name=t", "-c", "user.email=t@t"] + list(a), check=True, capture_output=True)  # noqa: E731
    git("init", "-q")
    (laptop / "a.txt").write_text("one\n")
    git("add", "a.txt")
    git("commit", "-q", "-m", "x")
    (laptop / "a.txt").write_text("two\n")                                   # pushed from a dirty tree
    st = code_revision.stamp(str(laptop))
    (board / "code_revision.json").write_text(json.dumps(st))
    rec = lr.code_record(str(board))
    assert rec["head"] == st["head"] and len(rec["head"]) == 40 and rec["dirty"] is True and rec["changed_files"] == ["a.txt"]
    assert rec["diff_sha256"] == lr.code_record(str(laptop))["diff_sha256"] and rec["error"] is None
    assert "code_revision.json" in rec["source"] and "sync-drone.sh push" in rec["source"] and rec["pushed_from"] == str(laptop)
    assert lr.code_record(str(laptop))["source"] == "git at launch"
    assert "none" in lr.code_record(str(tmp_path / "empty"))["source"]       # neither: said so, with git's error
