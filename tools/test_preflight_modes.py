"""preflight_day_one --all-modes: every detector mode timed by mode_probe, one advisory comparison table, with no board and no GPU.

    python3 -m pytest -q tools/test_preflight_modes.py

Covers the argument plumbing (the flag, each mode's bundle and mode_probe command: the mode, 30 fps, measured now, the form the launch
runs, the bundle's GSC net), the table built from canned mode_probe verdicts (a pass, a failed check, an error, no verdict), the
determinism of the record (the same verdicts give the same rows and text, whatever the order of their keys), the check rows (a mode
that does not keep up is a WARN, never a FAIL: advisory) and the engine check covering every mode's engines under --all-modes.
"""
import argparse
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import preflight_day_one as pf  # noqa: E402


def _stats(p50, p99):
    return {"n": 300, "mean": p50, "p50": p50, "p90": p99, "p99": p99, "max": p99}


def _verdict(mode, ok, main_lat, main_frac, gsc_lat=None, reasons=(), cores=1.5):
    meas = {"camera_hz": 30, "main": {"primary": {"ml_gsc": "the main net (ml_gsc)", "ml": "the main net (ml)",
                                                  "v1pv2_gsc": "V1pV2 (vision_node)"}.get(mode, "V3 (vision_node)"),
                                       "presented": 300, "processed": int(round(300 * main_frac)), "processed_frac": main_frac,
                                       "latency_ms": _stats(*main_lat), "processing_ms": _stats(main_lat[0] - 1, main_lat[1] - 1)},
            "cpu": {"children_cores": cores, "online_cores": 8}}
    meas["gsc"] = None if mode in ("v3", "ml") else {"latency_ms": _stats(*gsc_lat), "solved_hz": 29.912345}
    form = {"ml_gsc": "one process (ml_gsc_node: the main net and GSC in one CUDA context, two streams)",
            "v3_gsc": "two processes (vision_node + gsc_node)", "v3": "one process (vision_node)",
            "ml": "one process (ml_vision_node: the main net alone)", "v1pv2_gsc": "two processes (vision_node + gsc_node)"}[mode]
    return {"mode": mode, "pass": ok, "choice": "x", "reasons": list(reasons), "cached": False, "measurements": meas,
            "inputs": {"form": form, "power_mode": "NV Power Mode: 25W", "device": "Orin", "gsc_green_sms": 0}}


CANNED = {
    "v3_gsc": _verdict("v3_gsc", True, (14.04, 27.96), 0.99667, (31.2, 48.04)),
    "ml_gsc": _verdict("ml_gsc", False, (20.0, 41.25), 0.9, (35.0, 60.0),
                       reasons=["main: p99 processing 40.25 ms (need <= 28.33 ms: budget 33.33 ms at 30 Hz x margin 0.85)"]),
    "v3": _verdict("v3", True, (12.0, 22.5), 1.0, cores=1.1),
    "ml": _verdict("ml", True, (9.0, 12.5), 1.0, cores=0.6),
    "v1pv2_gsc": _verdict("v1pv2_gsc", False, (40.0, 52.0), 0.7, (33.0, 50.0),
                          reasons=["v1pv2: p99 processing 51.0 ms (need <= 28.33 ms: budget 33.33 ms at 30 Hz x margin 0.85)"]),
}


def _args(**kw):
    d = dict(drone="gollum", profile="course", laptop=True, probe_green_sms=0, out_dir="/tmp/x", ros_setup="/nonexistent/setup.bash",
             ws_setup=None, detector_mode=pf.DEFAULT_DETECTOR_MODE, all_modes=True, trt_root=None, fc_dump=None)
    d.update(kw)
    return argparse.Namespace(**d)


def test_the_flag_parses_and_defaults_off(tmp_path):
    ap_args = []
    seen = {}
    real = pf.check_all_modes, pf.check_replay, pf.check_fc
    try:
        pf.check_all_modes = lambda rep, a: seen.setdefault("all", a.all_modes)
        pf.check_replay = lambda rep, a: None
        pf.check_fc = lambda rep, a, d: None
        for flag in ([], ["--all-modes"]):
            seen.clear()
            pf.main(["--drone", "gollum", "--laptop", "--skip-replay", "--out-dir", str(tmp_path)] + flag)
            ap_args.append(seen.get("all"))
    finally:
        pf.check_all_modes, pf.check_replay, pf.check_fc = real
    assert ap_args == [None, True]              # without the flag the step does not run; with it, it does


def test_every_mode_and_its_order():
    assert pf.ALL_MODES == ("v3_gsc", "ml_gsc", "v3", "ml", "v1pv2_gsc") and set(pf.ALL_MODES) == set(pf.MODE_NODES)
    assert pf.MODE_NODES["ml"] == ("ml_vision_node",) and pf.MODE_NODES["v1pv2_gsc"] == ("vision_node", "gsc_node")
    assert set(pf.NO_GSC_MODES) == {"v3", "ml"}
    assert pf.TIMING_HZ == 30.0


def test_the_bundle_command_is_the_drone_launch_for_that_mode():
    for mode in pf.ALL_MODES:
        c = pf.mode_bundle_cmd(_args(), mode, "/o/b.json", "/o/runs")
        assert c[c.index("--set") + 1] == f"detector_mode={mode}" and c[c.index("--launch") + 1] == "drone"
        rest = c[c.index("--") + 1:]
        assert rest == ["--drone", "gollum", "--profile", "course", "--runs-dir", "/o/runs"]
        c = pf.mode_bundle_cmd(_args(fc_dump="D"), mode, "/o/b.json", "/o/runs")
        assert c[-2:] == ["--fc-dump", "D"]


def test_the_probe_command_per_mode():
    b = {"launch_args": {"ml_gsc_combined": ["true", "launch default"]},
         "node_params": {"gsc": {"gsc_onnx": "models/learned/g.onnx", "gsc_engine": "models/learned/g.int8.engine"}}}
    real = pf.probe_exe
    pf.probe_exe = lambda a: "/ws/install/lib/aigp_nodes/mode_probe"
    try:
        cmds = {m: pf.mode_probe_cmd(_args(), m, "/o/b.json", b, "/o/v.json", "/o") for m in pf.ALL_MODES}
        green = pf.mode_probe_cmd(_args(probe_green_sms=8), "v3_gsc", "/o/b.json", b, "/o/v.json", "/o")
    finally:
        pf.probe_exe = real
    val = lambda c, k: c[c.index(k) + 1]   # noqa: E731
    for m, c in cmds.items():
        assert c[0].endswith("mode_probe") and val(c, "--mode") == m and val(c, "--camera-hz") == "30" and val(c, "--force") == "1"
        assert val(c, "--require-node-params") == "1" and val(c, "--bundle") == "/o/b.json" and "--gsc-green-sms" not in c
    assert val(cmds["ml_gsc"], "--form") == "one" and val(cmds["v3_gsc"], "--form") == "two" and val(cmds["v3"], "--form") == "two"
    assert val(cmds["ml"], "--form") == "two" and val(cmds["v1pv2_gsc"], "--form") == "two"      # one is ml_gsc_node's alone
    assert val(cmds["v3_gsc"], "--gsc-engine") == "models/learned/g.int8.engine" and "--gsc-engine" not in cmds["v3"]
    assert "--gsc-engine" not in cmds["ml"] and val(cmds["v1pv2_gsc"], "--gsc-engine") == "models/learned/g.int8.engine"
    assert val(green, "--gsc-green-sms") == "8"
    b2 = dict(b, launch_args={"ml_gsc_combined": ["false", "command line"]})
    pf.probe_exe = lambda a: "mp"
    try:
        assert val(pf.mode_probe_cmd(_args(), "ml_gsc", "b", b2, "v", "o"), "--form") == "two"
    finally:
        pf.probe_exe = real


def test_rows_from_canned_verdicts():
    rows = [pf.mode_row(m, CANNED[m]) for m in pf.ALL_MODES]
    v3g, ml, v3, mlo, v1g = rows
    assert v3g["keeps_up"] is True and v3g["verdict"] == "keeps up" and v3g["primary"] == "V3"
    assert v3g["primary_latency_ms"] == [14.0, 28.0] and v3g["gsc_latency_ms"] == [31.2, 48.0] and v3g["kept_up_frac"] == 0.997
    assert v3g["gsc_solved_hz"] == 29.9 and v3g["form"].startswith("two processes")
    assert ml["keeps_up"] is False and ml["verdict"].startswith("may NOT keep up: main: p99 processing 40.25 ms")
    assert v3["gsc_latency_ms"] is None and v3["gsc_solved_hz"] is None and v3["keeps_up"] is True
    assert mlo["primary"] == "main net" and mlo["gsc_latency_ms"] is None and mlo["keeps_up"] is True
    assert v1g["primary"] == "V1pV2" and v1g["gsc_latency_ms"] == [33.0, 50.0] and v1g["keeps_up"] is False
    err = pf.mode_row("v3_gsc", dict(CANNED["v3_gsc"], **{"pass": False, "reasons": ["error: gsc process failed before measuring: x"]}))
    assert err["keeps_up"] is None and err["verdict"] == "could not run: gsc process failed before measuring: x"
    none = pf.mode_row("v3", None, "mode_probe exit 2: usage")
    assert none["keeps_up"] is None and none["verdict"] == "could not run: mode_probe exit 2: usage"


def test_table_text_and_record_are_deterministic():
    rows = [pf.mode_row(m, CANNED[m]) for m in pf.ALL_MODES]
    shuffled = {m: json.loads(json.dumps(CANNED[m], sort_keys=True)[::1]) for m in pf.ALL_MODES}
    for m in shuffled:                                   # the same verdicts with their keys in another order
        shuffled[m] = dict(reversed(list(shuffled[m].items())))
    rows2 = [pf.mode_row(m, shuffled[m]) for m in pf.ALL_MODES]
    a, b = pf.mode_table(rows, _args()), pf.mode_table(rows2, _args())
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    lines = a["text"].splitlines()
    assert lines[0].split()[0] == "mode" and [l.split()[0] for l in lines[2:]] == list(pf.ALL_MODES)
    assert "n/a (no GSC)" in lines[4] and "keeps up" in lines[2] and "may NOT keep up" in lines[3]
    assert "n/a (no GSC)" in lines[5] and "n/a (no GSC)" not in lines[6] and "may NOT keep up" in lines[6]
    assert a["advisory"] is True and a["camera_hz"] == 30.0 and a["budget_ms"] == 33.3 and a["modes"] == list(pf.ALL_MODES)


class _Rep:
    def __init__(self):
        self.rows, self.meta = {}, {}

    def add(self, name, status, detail, fix=None, data=None):
        self.rows[name] = (status, detail)


def test_check_all_modes_rows_are_advisory(tmp_path):
    """canned probes: a mode that keeps up is a PASS, one that does not a WARN (never a FAIL), and the table lands in the report"""
    setup = tmp_path / "ws" / "install" / "setup.bash"
    exe = tmp_path / "ws" / "install" / "lib" / "aigp_nodes" / "mode_probe"
    exe.parent.mkdir(parents=True)
    setup.write_text("")
    exe.write_text("#!/bin/sh\n")
    os.chmod(exe, 0o755)
    ros = tmp_path / "ros.bash"
    ros.write_text("")
    real = pf.run, pf.REPO, pf.on_jetson
    repo = tmp_path / "repo"
    (repo / "models" / "probe").mkdir(parents=True)
    (repo / "models" / "probe" / "probe_clip.mkv").write_text("")

    def fake_run(cmd, timeout=30, shell=False):
        if "bundle.py" in " ".join(cmd):
            out = cmd[cmd.index("--out") + 1]
            json.dump({"launch_args": {"ml_gsc_combined": ["true", "launch default"]}, "node_params": {"gsc": {}}}, open(out, "w"))
            return 0, "bundle written"
        body = cmd[-1]
        mode = body.split("'--mode' '")[1].split("'")[0]
        vpath = body.split("'--verdict' '")[1].split("'")[0]
        json.dump(CANNED[mode], open(vpath, "w"))
        return 0, ""
    try:
        pf.run, pf.REPO, pf.on_jetson = fake_run, str(repo), (lambda: False)
        rep = _Rep()
        table = pf.check_all_modes(rep, _args(out_dir=str(tmp_path / "out"), ros_setup=str(ros), ws_setup=str(setup)))
    finally:
        pf.run, pf.REPO, pf.on_jetson = real
    assert rep.rows["mode timing: v3_gsc"][0] == pf.PASS and rep.rows["mode timing: ml_gsc"][0] == pf.WARN
    assert rep.rows["mode timing: v3"][0] == pf.PASS and all(s != pf.FAIL for s, _ in rep.rows.values())
    assert rep.rows["mode timing: ml"][0] == pf.PASS and rep.rows["mode timing: v1pv2_gsc"][0] == pf.WARN
    assert rep.meta["mode_table"] is table and [r["mode"] for r in table["rows"]] == list(pf.ALL_MODES)
    assert table["rows"][0]["verdict_file"] == os.path.join("mode_table", "v3_gsc", "verdict.json")


def test_without_a_workspace_every_mode_skips_on_a_laptop(tmp_path):
    rep = _Rep()
    t = pf.check_all_modes(rep, _args(out_dir=str(tmp_path)))
    assert [rep.rows[f"mode timing: {m}"][0] for m in pf.ALL_MODES] == [pf.SKIP] * len(pf.ALL_MODES)
    assert all(r["keeps_up"] is None for r in t["rows"])


def test_all_modes_checks_every_engine(tmp_path):
    real, pf.REPO = pf.REPO, str(tmp_path)               # an empty checkout: wanted engines WARN on a laptop, unwanted ones SKIP
    try:
        for mode in pf.ALL_MODES:
            rep = _Rep()
            pf.check_engines(rep, _args(detector_mode=mode, all_modes=True))
            assert {k: s for k, (s, _) in rep.rows.items()} == {"engine: main net": pf.WARN, "engine: GSC": pf.WARN}, mode
        rep = _Rep()
        pf.check_engines(rep, _args(detector_mode="v3", all_modes=False))
        assert {k: s for k, (s, _) in rep.rows.items()} == {"engine: main net": pf.SKIP, "engine: GSC": pf.SKIP}
        for mode, want in (("ml", {"engine: main net": pf.WARN, "engine: GSC": pf.SKIP}),          # the main net alone
                           ("v1pv2_gsc", {"engine: main net": pf.SKIP, "engine: GSC": pf.WARN})):  # GSC's engine only
            rep = _Rep()
            pf.check_engines(rep, _args(detector_mode=mode, all_modes=False))
            assert {k: s for k, (s, _) in rep.rows.items()} == want, mode
    finally:
        pf.REPO = real


def test_probe_exe_is_where_the_launch_finds_it(tmp_path):
    """colcon's isolated install (install/aigp_nodes/lib/aigp_nodes/, what get_package_prefix gives the launch) first, else a merged one"""
    setup = tmp_path / "install" / "setup.bash"
    setup.parent.mkdir()
    setup.write_text("")
    a = _args(ws_setup=str(setup))
    assert pf.probe_exe(a) == str(tmp_path / "install" / "aigp_nodes" / "lib" / "aigp_nodes" / "mode_probe")   # neither there: the isolated one
    merged = tmp_path / "install" / "lib" / "aigp_nodes" / "mode_probe"
    merged.parent.mkdir(parents=True)
    merged.write_text("")
    assert pf.probe_exe(a) == str(merged)
    iso = tmp_path / "install" / "aigp_nodes" / "lib" / "aigp_nodes" / "mode_probe"
    iso.parent.mkdir(parents=True)
    iso.write_text("")
    assert pf.probe_exe(a) == str(iso)


def test_the_run_files_mode_is_the_replays(tmp_path):
    """--run's file names the mode the replay runs (2026-12-06: before, a --run in another mode replayed ml_gsc); a typed --detector-mode
    that disagrees is refused"""
    seen = {}
    real = pf.check_replay, pf.check_fc, pf.check_all_modes
    try:
        pf.check_replay = lambda rep, a: seen.setdefault("mode", a.detector_mode)
        pf.check_fc = lambda rep, a, d: None
        for want in ("ml", "v1pv2_gsc", "ml_gsc"):           # every planned file is ml_gsc: another mode is a file of one's own
            seen.clear()
            run = str(tmp_path / f"{want}.yaml")
            with open(os.path.join(pf.REPO, "runs", "planned", "ml_gsc_course_tilt00_lap60.yaml"), encoding="utf-8") as f:
                text = f.read().replace("detector_mode: ml_gsc", f"detector_mode: {want}")
            with open(run, "w", encoding="utf-8") as f:
                f.write(text.replace("gate_detector: learned", "gate_detector: " + dict(v1pv2_gsc="V1pV2").get(want, "learned")))
            pf.main(["--drone", "gollum", "--laptop", "--run", run, "--out-dir", str(tmp_path)])
            assert seen["mode"] == want, run
        with pytest.raises(SystemExit):
            pf.main(["--drone", "gollum", "--laptop", "--run", "runs/planned/ml_gsc_course_tilt00_lap60.yaml", "--detector-mode", "ml",
                     "--out-dir", str(tmp_path)])
    finally:
        pf.check_replay, pf.check_fc, pf.check_all_modes = real


def test_a_value_entry_is_not_a_missing_model_file(tmp_path):
    """the replay's launch_settings row: model.main_net_decoder (the stage-D engine sidecar's decoder name: a value, no file, no sha256)
    is not a missing file; a file entry without its file still is"""
    run = tmp_path / "run"
    run.mkdir()
    ls = {"detector_mode": {"value": "ml_gsc"}, "probe_strict": {"value": "true"},
          "model.main_net_engine": {"value": "/m/x.engine", "sha256": "ab" * 32},
          "model.main_net_decoder": {"value": "rtmo_dcc_cpu", "source": "the engine's sidecar `decoder`"},
          "model_manifest": {"value": "models-2026-11-23"}}
    b = {"launch_settings": ls, "seq": {"native_cuda": pf.yaml_profile_native_cuda("course")}}
    (run / "bundle.json").write_text(json.dumps(b))
    rep = _Rep()
    a = _args(detector_mode="ml_gsc", advisory_probe=False)
    pf.rep_results(rep, a, str(run), "")
    assert rep.rows["replay: launch_settings"][0] == pf.PASS, rep.rows["replay: launch_settings"]
    ls["model.gsc_engine"] = {"value": "/m/g.engine", "sha256": None, "missing": True}
    (run / "bundle.json").write_text(json.dumps(b))
    rep = _Rep()
    pf.rep_results(rep, a, str(run), "")
    st, detail = rep.rows["replay: launch_settings"]
    assert st == pf.FAIL and "model.gsc_engine: file missing" in detail and "main_net_decoder" not in detail


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
