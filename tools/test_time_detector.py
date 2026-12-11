"""tools/time_detector.py: the argument handling, the power-mode gate, the rows, the margin verdict and the timing run file of a mode the
run file does not fly. No board, no GPU, no ROS. Run: python3 -m pytest tools/test_time_detector.py"""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "onboard"))
import time_detector as td  # noqa: E402


# ---------------------------------------------------------------------------------------------- arguments
def test_defaults_are_the_day_one_file_every_mode():
    a = td.build_args([])
    assert a.run == "runs/planned/ml_gsc_course_tilt00_lap60.yaml" and os.path.isfile(os.path.join(REPO, a.run))
    assert a.modes == ["ml_gsc", "v3_gsc", "v3", "ml", "v1pv2_gsc"] and a.clips is None and not a.no_build


@pytest.mark.parametrize("argv", [
    ["--modes", "v4"],
    ["--modes", "ml_gsc,ml_gsc"],
    ["--modes", ""],
    ["--net-onnx", "x.onnx", "--net-engine", "x.engine"],        # one main net, one way
    ["--modes", "v3_gsc", "--net-engine", "x.engine"],          # the main net runs only in ml_gsc and ml
    ["--modes", "v1pv2_gsc,v3", "--net-onnx", "x.onnx"],
    ["--gsc-onnx", "g.onnx"],                                    # the ONNX is what the engine is built from: the engine is named
    ["--modes", "v3", "--gsc-engine", "g.engine"],              # v3 runs no GSC
    ["--modes", "ml,v3", "--gsc-engine", "g.engine"],           # nor does ml
    ["--net-engine", "x.engine", "--net-decode", "rtmo_head"],   # a decode is for a build
    ["--min-measure-s", "0"],
])
def test_bad_arguments_are_refused(argv):
    with pytest.raises(SystemExit) as e:
        td.build_args(argv)
    assert e.value.code == 2


def test_good_arguments():
    a = td.build_args(["--modes", "ml_gsc", "--net-onnx", "models/learned/new.onnx", "--clips", "0185_stack,0200_dense", "--no-build"])
    assert a.modes == ["ml_gsc"] and a.net_onnx and a.no_build
    a = td.build_args(["--gsc-engine", "g.int8.engine", "--gsc-onnx", "g.onnx", "--modes", "v3_gsc,ml_gsc"])
    assert a.modes == ["v3_gsc", "ml_gsc"]
    a = td.build_args(["--modes", "ml", "--net-engine", "x.engine"])            # ml runs the main net (2026-12-06)
    assert a.modes == ["ml"] and a.net_engine
    a = td.build_args(["--modes", "ml,v1pv2_gsc", "--gsc-engine", "g.int8.engine"])   # v1pv2_gsc runs GSC
    assert a.modes == ["ml", "v1pv2_gsc"]


def test_another_drones_default_run_file_is_refused():
    run = {"drone": "gollum"}
    why = td.wrong_drone(td.build_args([]), run, "gimli")
    assert "this board is gimli" in why and "--drone gimli" in why
    assert td.wrong_drone(td.build_args([]), run, "gollum") is None
    assert td.wrong_drone(td.build_args([]), run, None) is None                       # a laptop has no ~/.drone_name
    assert td.wrong_drone(td.build_args(["--drone", "gimli"]), run, "gimli") is None
    assert td.wrong_drone(td.build_args(["--run", td.DEFAULT_RUN]), run, "gimli") is None      # typed: meant


def test_usage_exit_code_from_the_command_line():
    p = subprocess.run([sys.executable, "-s", os.path.join(HERE, "time_detector.py"), "--modes", "nope"], capture_output=True, text=True)
    assert p.returncode == 2 and "--modes nope" in p.stderr


# ---------------------------------------------------------------------------------------------- the clips
def test_clip_registry_and_resolution(tmp_path):
    import yaml
    reg = yaml.safe_load(open(os.path.join(REPO, td.CLIPS_FILE), encoding="utf-8"))
    names = [n for n, _ in td.resolve_clips(None, reg)]
    assert names == ["0122_probe", "0185_stack", "0185_dense", "0200_dense"]
    for n, c in reg["clips"].items():
        assert c["file"].startswith("models/probe/") and c["file"].endswith(".mkv"), n
        assert c["source"].split("/")[1][:4] in ("0122", "0185", "0200"), n
        assert 150 <= c["frames"] <= 600, n                  # 5-20 s at 30 fps
    assert td.resolve_clips("0185_stack", reg) == [("0185_stack", os.path.join(REPO, "models/probe/timing_0185_stack.mkv"))]
    p = tmp_path / "mine.mkv"
    assert td.resolve_clips(str(p), reg) == [("mine", str(p))]
    with pytest.raises(ValueError):
        td.resolve_clips("0185_nonsense", reg)


def test_every_registry_clip_is_in_the_newest_manifest():
    import yaml
    from seqlib import launch_record as lr
    _, path = lr.newest_manifest(REPO)
    rows = lr.read_manifest(path)
    reg = yaml.safe_load(open(os.path.join(REPO, td.CLIPS_FILE), encoding="utf-8"))
    for n, c in reg["clips"].items():
        for f in (c["file"], c["file"] + ".pose.csv"):
            assert f in rows and not rows[f][1], f"{n}: {f} is not a required row of {path}"


def test_frames_and_window(tmp_path):
    p = tmp_path / "c.mkv"
    (tmp_path / "c.mkv.pose.csv").write_text("# probe_clip.py ...\n# TIMING ONLY: ...\nk,t_s,n,e,d,roll_rad,pitch_rad,yaw_rad\n" +
                                             "".join(f"{k},0.1,0,0,0,0,0,0\n" for k in range(360)))
    assert td.clip_frames(str(p)) == 360
    assert td.clip_frames(str(tmp_path / "none.mkv")) is None
    assert td.measure_s(360, 10) == 12.0 and td.measure_s(150, 10) == 10.0


def test_probe_argv_overrides_come_last():
    base = ["mode_probe", "--bundle", "b.json", "--gsc-onnx", "o.onnx", "--gsc-engine", "e.engine"]
    cmd = td.probe_argv(base, 360, 12.0, 3.0, net_engine="/m/new.engine", gsc_engine="/m/g.int8.engine")
    assert cmd[:len(base)] == base
    tail = cmd[len(base):]
    assert tail[tail.index("--clip-max-frames") + 1] == "360" and tail[tail.index("--measure-s") + 1] == "12"
    assert tail[tail.index("--net-engine") + 1] == "/m/new.engine"
    assert tail[tail.index("--gsc-engine") + 1] == "/m/g.int8.engine"
    assert "--net-engine" not in td.probe_argv(base, 150, 10, 3)


# ---------------------------------------------------------------------------------------------- power mode
def test_power_mode_gate():
    s, t = td.power_verdict(dict(jetson=True, power_mode="25W", gpu_clock_hz=408000000, gpu_clock_max_hz=408000000))
    assert s == "PASS" and "408 MHz" in t
    assert td.power_verdict(dict(jetson=True, power_mode="MODE_25W"))[0] == "PASS"
    for m in ("MAXN", "15W", "10W", "40W"):
        s, t = td.power_verdict(dict(jetson=True, power_mode=m))
        assert s == "REFUSED" and m in t and "Nothing was changed" in t, m
    assert td.power_verdict(dict(jetson=True, power_mode=None, nvpmodel=None))[0] == "REFUSED"
    s, t = td.power_verdict(dict(jetson=False, power_mode=None, device="NVIDIA GeForce RTX 4090 Laptop GPU"))
    assert s == "LAPTOP" and "not a Jetson" in t and "never the Orin's" in t


def test_a_jetson_not_at_25w_is_refused_before_anything_is_timed(tmp_path, monkeypatch):
    monkeypatch.setattr(td, "power_state", lambda: dict(jetson=True, power_mode="MAXN", nvpmodel="NV Power Mode: MAXN", gpu_clock_hz=None,
                                                        gpu_clock_max_hz=None, device=None))
    monkeypatch.setattr(td, "other_jobs", lambda: [])
    ran = []
    monkeypatch.setattr(td, "run_cmd", lambda *a, **k: ran.append(a) or (0, ""))
    assert td.main(["--out-dir", str(tmp_path)]) == td.EXIT_REFUSED
    rec = json.load(open(tmp_path / "timing.json", encoding="utf-8"))
    assert rec["power"]["status"] == "REFUSED" and rec["rows"] == [] and "REFUSED" in rec["verdict"]
    assert not ran                                            # no bundle, no probe
    assert "MAXN" in (tmp_path / "timing.txt").read_text(encoding="utf-8")


def test_overall_exit_codes():
    ok = dict(ok=True, verdict="PASS", margin_ms=9.0, worst_clip="0185_stack")
    bad = dict(ok=False, verdict="FAIL ...", margin_ms=-1.0, worst_clip="0185_stack")
    assert td.overall("REFUSED", {})[0] == td.EXIT_REFUSED
    code, text = td.overall("PASS", {"ml_gsc": ok})
    assert code == 0 and text.startswith("Orin at 25 W") and "+9.0 ms" in text
    code, text = td.overall("LAPTOP", {"ml_gsc": ok})
    assert code == 0 and text.startswith("LAPTOP")
    assert td.overall("PASS", {"ml_gsc": ok, "v3": bad})[0] == td.EXIT_FAIL


# ---------------------------------------------------------------------------------------------- rows and the verdict
def _st(p50, p99, mx=None):
    return dict(n=300, mean=p50, p50=p50, p90=p99, p99=p99, max=mx if mx is not None else p99 + 1)


def _verdict(p99=19.7, ok=True, gsc=True, reasons=()):
    meas = dict(clip_frames=360, tap="960x540", budget_ms=33.3333,
                main=dict(presented=360, processed=358, processed_frac=358 / 360, late_frames=2, over_budget_processing=0,
                          processing_ms=_st(12.3, p99), latency_ms=_st(12.4, p99 + 0.1), letterbox_ms=_st(1.0, 1.5),
                          tensorrt_ms=_st(5.8, 11.2), decode_ms=_st(0.4, 0.8), pose_stage_ms=_st(4.7, 8.9)),
                gsc=dict(solved_hz=29.99, late_frames=0, latency_ms=_st(14.2, 25.5), net_wall_ms=_st(3.9, 6.8), chain_wall_ms=_st(10.1, 19.1)) if gsc else None,
                cpu=dict(children_cores=0.948))
    return {"pass": ok, "reasons": list(reasons), "thresholds": dict(budget_ms=33.3333, margin=0.85), "measurements": meas,
            "inputs": dict(device="Orin (sm_87)", power_mode="25W")}


def test_row_headroom_dropped_late_and_stages():
    r = td.timing_row("ml_gsc", "0185_stack", _verdict())
    assert r["ok"] is True and r["verdict"] == "PASS"
    assert r["headroom_ms"] == pytest.approx(8.6, abs=0.06) and r["budget_headroom_ms"] == pytest.approx(13.6, abs=0.06)
    assert r["dropped"] == 2 and r["late"] == 2 and r["kept_frac"] == pytest.approx(0.9944, abs=1e-4)
    assert set(r["stages"]) == {"letterbox", "tensorrt", "decode", "pose"} and r["stages"]["tensorrt"]["p99"] == 11.2
    assert r["gsc"]["solved_hz"] == 30.0 and r["gsc"]["gsc chain"]["p99"] == 19.1
    v3 = td.timing_row("v3", "0200_dense", _verdict(gsc=False))
    assert set(v3["stages"]) == {"v3 total"} and v3["gsc"] is None


def test_row_failure_and_error():
    r = td.timing_row("ml_gsc", "0185_dense", _verdict(p99=30.1, ok=False, reasons=["main: p99 processing 30.1 ms > 28.3 ms"]))
    assert r["ok"] is False and r["verdict"].startswith("FAIL: main: p99") and r["headroom_ms"] < 0
    r = td.timing_row("ml_gsc", "x", _verdict(ok=False, reasons=["error: gsc: no engine"]))
    assert r["ok"] is None and r["verdict"] == "could not run: gsc: no engine"
    r = td.timing_row("v3_gsc", "x", None, "mode_probe exit 2: boom")
    assert r["ok"] is None and "boom" in r["verdict"] and r["headroom_ms"] is None
    # an older mode_probe without late counts: the row says nothing rather than 0
    v = _verdict()
    del v["measurements"]["main"]["late_frames"]
    assert td.timing_row("ml_gsc", "x", v)["late"] is None


def test_mode_verdict_is_the_worst_clip():
    rows = [td.timing_row("ml_gsc", "0122_probe", _verdict(p99=15.0)), td.timing_row("ml_gsc", "0185_stack", _verdict(p99=24.0)),
            td.timing_row("v3", "0122_probe", _verdict(p99=29.0, ok=False, gsc=False, reasons=["main: p99 29 > 28.3"])),
            td.timing_row("v3", "0185_stack", _verdict(p99=20.0, gsc=False))]
    v = td.mode_verdicts(rows, ["ml_gsc", "v3", "v3_gsc"])
    assert v["ml_gsc"]["ok"] and v["ml_gsc"]["worst_clip"] == "0185_stack" and v["ml_gsc"]["margin_ms"] == pytest.approx(4.3, abs=0.06)
    assert not v["v3"]["ok"] and "FAIL on 1 of 2" in v["v3"]["verdict"] and v["v3"]["margin_ms"] < 0
    assert not v["v3_gsc"]["ok"] and "not timed" in v["v3_gsc"]["verdict"]
    text = td.table_text(rows, "LAPTOP x")
    assert "headroom to 28.3 / 33.3" in text and "0185_stack" in text and "stages:" in text and "tensorrt" in text
    json.dumps(rows)                                          # the record is plain JSON


# ---------------------------------------------------------------------------------------------- the timing run file of another mode
def test_run_file_of_another_mode_changes_only_the_mode_keys():
    import yaml
    run = yaml.safe_load(open(os.path.join(REPO, td.DEFAULT_RUN), encoding="utf-8"))
    assert td.mode_run_yaml(run, "ml_gsc") is None            # its own mode: the file as is
    for mode, det, preset in (("v3_gsc", "V3", "gpn"), ("v3", "V3", "none"), ("ml", "learned", "gpn"), ("v1pv2_gsc", "V1pV2", "gpn")):
        d = td.mode_run_yaml(run, mode)
        assert d["launch"]["detector_mode"] == mode and d["gate_detector"] == det and d["gate_map_preset"] == preset
        changed = {k for k in set(run) | set(d) if run.get(k) != d.get(k)}
        assert changed <= {"launch", "gate_detector", "gate_map_preset", "gate_map_view_corr"}, changed
        assert {k for k in run["launch"] if run["launch"][k] != d["launch"][k]} == {"detector_mode"}
        assert d["node_params"] == run["node_params"] and d["camera_tilt_planned_deg"] == run["camera_tilt_planned_deg"]
    assert run["launch"]["detector_mode"] == "ml_gsc"         # the loaded run file itself is untouched
