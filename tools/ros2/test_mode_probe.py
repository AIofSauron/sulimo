"""The startup self-check (ros2_ws/src/aigp_nodes/launch/aigp_launch_common.py) with a fake probe and fake bundles: it is advisory
and never changes the mode (pass -> ml_gsc runs; fail -> ml_gsc runs and a WARNING banner; could not run -> the same; probe_strict ->
raises), v3 / v3_gsc are never probed, detector_mode:=auto is refused, and the fallbacks of run_probe (a missing probe, a crash, a
hang, a bad verdict) are "could not run". No ROS needed: the launch modules the file imports are stubbed for the test.

    python3 -m pytest -q tools/ros2/test_mode_probe.py
"""
import importlib.util
import json
import os
import stat
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
COMMON = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch", "aigp_launch_common.py")


class _LC:                                    # launch.substitutions.LaunchConfiguration: the context is a dict of the arguments
    def __init__(self, k):
        self.k = k

    def perform(self, context):
        return context[self.k]                # KeyError: an argument the launch does not declare (_arg -> "")


def _stub_modules():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        return m
    dummy = type("Dummy", (), {"__init__": lambda self, *a, **k: None})
    return {
        "ament_index_python": mod("ament_index_python"),
        "ament_index_python.packages": mod("ament_index_python.packages", get_package_share_directory=lambda p: "/nonexistent",
                                           get_package_prefix=lambda p: "/nonexistent"),
        "launch": mod("launch"),
        "launch.actions": mod("launch.actions", DeclareLaunchArgument=dummy, EmitEvent=dummy, ExecuteProcess=dummy, RegisterEventHandler=dummy),
        "launch.event_handlers": mod("launch.event_handlers", OnProcessExit=dummy),
        "launch.events": mod("launch.events", Shutdown=dummy),
        "launch.substitutions": mod("launch.substitutions", LaunchConfiguration=_LC),
        "launch_ros": mod("launch_ros"),
        "launch_ros.actions": mod("launch_ros.actions", Node=dummy),
    }


@pytest.fixture()
def common(tmp_path, monkeypatch):
    saved = {k: sys.modules.get(k) for k in _stub_modules()}
    sys.modules.update(_stub_modules())
    try:
        spec = importlib.util.spec_from_file_location("aigp_launch_common_under_test", COMMON)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    made = []

    def fake_make_bundle(args):              # bundle.py's file: argv, and the vision section the options imply
        launch_args = None
        if isinstance(args, dict):           # the launch's plan (run_file.plan): its argv, and the resolution bundle.py would write
            launch_args = {k: v[0] for k, v in args["launch_args"].items()}
            args = args["argv"]
        args = list(args)
        det = m._opt(args, "--gate-detector") or "V3"
        no_cam = "--no-camera" in args
        b = dict(argv=args, log=dict(runs_dir=str(tmp_path / "runs")))
        if launch_args is not None:
            b["launch_args"] = launch_args
        if not no_cam:
            b["vision"] = dict(map_mode=True, detector=dict(mode="learned" if det == "learned" else det), camera=dict(fps=30))
        path = tmp_path / ("bundle_%d.json" % len(made))
        path.write_text(json.dumps(b))
        made.append(args)
        return str(path)

    monkeypatch.setattr(m, "_make_bundle", fake_make_bundle)
    m._real_v3_gpu_info = m.v3_gpu_info              # the board's answer (a CUDA build, a device) unless a test says otherwise
    monkeypatch.setattr(m, "v3_gpu_info", lambda want, exe=None, timeout_s=30.0: dict(GPU, v3_cuda=want))
    monkeypatch.setattr(m, "repo_dir", lambda: REPO)
    m._made = made
    return m


def ctx(**kw):
    base = dict(bundle="", args="--drone gollum --profile course", detector_mode="ml_gsc", ml_gsc_combined="false", probe="true", probe_strict="false",
                probe_clip="", probe_camera_hz="", probe_margin="", probe_force="false", probe_timeout_s="120", net_engine="",
                net_topk="", gsc_onnx="", gsc_engine="", gsc_cam="", gsc="false")
    base.update(kw)
    return base


class FakeProbe:
    def __init__(self, choice, reasons=(), failed=False):
        self.choice, self.reasons, self.failed, self.calls = choice, list(reasons), failed, []

    def __call__(self, context, bundle):
        self.calls.append(json.load(open(bundle)))
        if self.failed:                                  # run_probe's _unrunnable()
            return dict(choice=None, reasons=self.reasons, probe_failed=True)
        return dict(choice=self.choice, reasons=self.reasons, cached=False, measurements=dict(main=dict(processing_ms=dict(p99=9.0))))


def _b(path):
    return json.load(open(path))


def test_pass_runs_ml_gsc_and_says_so(common, capsys):
    p = FakeProbe("ml_gsc")
    det, gsc, mode, bundle = common.mode_and_bundle(ctx(), probe=p)
    assert (det, gsc, mode) == ("learned", True, "ml_gsc")
    assert len(p.calls) == 1 and common._opt(p.calls[0]["argv"], "--gate-detector") == "learned"
    b = _b(bundle)
    assert common._opt(b["argv"], "--run-config") == "runs/detector/ml_main_net.yaml"
    assert b["mode_probe"]["outcome"] == "pass" and b["mode_probe"]["advisory"] is True and b["mode_probe"]["mode_run"] == "ml_gsc"
    assert len(common._made) == 1                       # the probed bundle is the one flown
    out = capsys.readouterr().out
    assert "self-check passed" in out and "WARNING" not in out


def test_cached_pass_is_labelled_with_its_age(common, capsys):
    class Cached(FakeProbe):
        def __call__(self, context, bundle):
            return dict(super().__call__(context, bundle), cached=True, cached_age_s=3 * 3600 + 12 * 60 + 5)
    common.mode_and_bundle(ctx(), probe=Cached("ml_gsc"))
    assert "self-check passed: ml_gsc keeps up (cached, age 3 h 12 min)" in capsys.readouterr().out
    assert common._cached_label(dict(cached=True)) == " (cached, age unknown)"
    assert common._cached_label(dict(cached=True, cached_age_s=42)) == " (cached, age 42 s)"
    assert common._cached_label(dict(cached=False)) == ""


def test_fail_still_runs_ml_gsc_with_a_warning(common, capsys):
    p = FakeProbe("v3_gsc", ["main: p99 processing 31.0 ms (need <= 28.3 ms)"])
    det, gsc, mode, bundle = common.mode_and_bundle(ctx(), probe=p)
    assert (det, gsc, mode) == ("learned", True, "ml_gsc")           # never switched
    b = _b(bundle)
    assert common._opt(b["argv"], "--gate-detector") == "learned" and common._opt(b["argv"], "--run-config")
    assert b["mode_probe"]["outcome"] == "fail" and b["mode_probe"]["mode_run"] == "ml_gsc" and b["mode_probe"]["reasons"] == p.reasons
    out = capsys.readouterr().out
    assert "WARNING" in out and "may NOT keep up" in out and "p99 processing 31.0 ms" in out and "ANYWAY" in out
    assert out.count("\n") >= 5                                      # a banner, not a line


def test_unrunnable_check_warns_and_runs_ml_gsc(common, capsys):
    p = FakeProbe(None, ["no probe at /x/mode_probe (aigp_nodes built without TensorRT / nvcc?)"], failed=True)
    det, gsc, mode, bundle = common.mode_and_bundle(ctx(), probe=p)
    assert (det, gsc, mode) == ("learned", True, "ml_gsc")
    assert _b(bundle)["mode_probe"]["outcome"] == "unrunnable"
    out = capsys.readouterr().out
    assert "WARNING" in out and "COULD NOT RUN" in out and "no probe at /x/mode_probe" in out and "ANYWAY" in out


def test_strict_aborts_on_fail_and_on_unrunnable_never_switching(common):
    for p, word in ((FakeProbe("v3_gsc", ["cpu 0.9"]), "failed"), (FakeProbe(None, ["no clip"], failed=True), "could not run")):
        with pytest.raises(RuntimeError, match=word):
            common.mode_and_bundle(ctx(probe_strict="true"), probe=p)
    common.mode_and_bundle(ctx(probe_strict="true"), probe=FakeProbe("ml_gsc"))        # a pass is fine


def test_probe_off_is_not_run(common):
    def boom(context, bundle):
        raise AssertionError("the probe ran with probe:=false")
    d, g, m, bundle = common.mode_and_bundle(ctx(probe="false"), probe=boom)
    assert m == "ml_gsc" and "mode_probe" not in _b(bundle)
    d, g, m, bundle = common.mode_and_bundle(ctx(probe=""), probe=boom)                # an undeclared argument is off
    assert m == "ml_gsc"


def test_explicit_v3_modes_are_never_probed(common):
    def boom(context, bundle):
        raise AssertionError("the probe ran for a mode it does not time")
    for mode, det in (("v3_gsc", "cpp"), ("v3", "cpp"), ("v1pv2_gsc", "cpp"), ("ml", "learned")):     # ml, v1pv2_gsc: 2026-12-06
        d, g, m, bundle = common.mode_and_bundle(ctx(detector_mode=mode, probe_strict="true"), probe=boom)
        assert (d, m) == (det, mode)
        assert "mode_probe" not in _b(bundle)
    d, g, m, bundle = common.mode_and_bundle(ctx(detector_mode=""), probe=boom)      # unset: the graph as before
    assert (d, g, m) == ("cpp", False, None)


def test_none_mode_is_the_empty_mode(common):
    """detector_mode:=none (Humble's `ros2 launch` refuses an empty value on the command line) resolves exactly as empty"""
    def boom(context, bundle):
        raise AssertionError("the probe ran with no mode")
    for det, gsc in (("", "false"), ("learned", "false"), ("", "true")):
        e = common.detector_mode(ctx(detector_mode="", detector=det, gsc=gsc))
        assert e[2] is None
        assert common.detector_mode(ctx(detector_mode="none", detector=det, gsc=gsc)) == e
        assert common.detector_mode(ctx(detector_mode=" none ", detector=det, gsc=gsc)) == e
    d, g, m, bundle = common.mode_and_bundle(ctx(detector_mode="none"), probe=boom)
    assert (d, g, m) == ("cpp", False, None)
    from seqlib import launch_keys, run_file
    assert launch_keys.LAUNCH_KEYS["detector_mode"].count("none") == 1 and "none" not in run_file.DETECTOR_MODES
    # the run file's resolution: an unknown-to-the-table mode (none, empty) adds no mode options, same plan either way
    for mode in ("", "none"):
        la, _ = run_file.resolve_launch_args(["--drone", "gollum", "--profile", "course"], "gazebo", {"detector_mode": mode})
        assert la["detector_mode"][0] == mode and la["detector_mode"][0] not in run_file.DETECTOR_MODES


def test_auto_is_refused(common):
    p = FakeProbe("ml_gsc")
    with pytest.raises(RuntimeError, match="auto was removed 2026-11-10"):
        common.mode_and_bundle(ctx(detector_mode="auto"), probe=p)
    with pytest.raises(RuntimeError, match="v3_gsc"):
        common.detector_mode(ctx(detector_mode="auto"))
    assert not p.calls and not common._made


def test_a_contradicting_option_is_refused_before_any_probe(common):
    p = FakeProbe("ml_gsc")
    with pytest.raises(RuntimeError, match="--gate-detector"):
        common.mode_and_bundle(ctx(args="--drone gollum --gate-detector V3"), probe=p)
    with pytest.raises(RuntimeError, match="--run-config"):
        common.mode_and_bundle(ctx(args="--drone gollum --run-config runs/other.yaml"), probe=p)
    assert not p.calls


def test_a_given_bundle_is_probed_in_a_copy(common):
    ml = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    p = FakeProbe("v3_gsc", ["gsc: solved 20 frames/s (need >= 28.5)"])
    d, g, m, bundle = common.mode_and_bundle(ctx(bundle=ml, args=""), probe=p)
    assert m == "ml_gsc" and len(p.calls) == 1 and bundle != ml and "mode_probe" not in _b(ml)
    assert _b(bundle)["mode_probe"]["outcome"] == "fail"
    v3g = common._make_bundle(["--drone", "gollum", "--gate-detector", "V3", "--gate-map-preset", "gpn"])
    with pytest.raises(RuntimeError, match="needs a bundle made with"):                 # a bundle for another mode is refused
        common.mode_and_bundle(ctx(bundle=v3g, args=""), probe=FakeProbe("ml_gsc"))


def _exe(tmp_path, body):
    p = tmp_path / "fake_probe.sh"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def _verdict_arg():
    return 'V=""; while [ $# -gt 0 ]; do [ "$1" = --verdict ] && V=$2; shift; done'


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_run_probe_fallbacks(common, tmp_path):
    bundle = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    c = ctx(probe_timeout_s="1")
    v = common.run_probe(c, bundle, exe=str(tmp_path / "missing"))
    assert v["probe_failed"] and "no probe" in v["reasons"][0]
    v = common.run_probe(c, bundle, exe=_exe(tmp_path, "exit 1"))
    assert v["probe_failed"] and "no verdict" in v["reasons"][0]
    v = common.run_probe(c, bundle, exe=_exe(tmp_path, _verdict_arg() + '\necho \'{"choice": "maybe"}\' > "$V"'))
    assert v["probe_failed"]
    common.PROBE_GRACE_S = 0.5
    v = common.run_probe(c, bundle, exe=_exe(tmp_path, "exec sleep 30"))
    assert v["probe_failed"] and "did not finish" in v["reasons"][0]
    v = common.run_probe(c, bundle, exe=_exe(tmp_path, _verdict_arg() + '\necho \'{"choice": "ml_gsc", "reasons": []}\' > "$V"'))
    assert v["choice"] == "ml_gsc"
    v = common.run_probe(c, bundle, exe=_exe(tmp_path, 'echo \'{"choice": "v3_gsc", "reasons": ["cpu"]}\''))   # stdout only
    assert v["choice"] == "v3_gsc" and v["reasons"] == ["cpu"]


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_run_probe_passes_the_launch_arguments(common, tmp_path):
    bundle = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    log = tmp_path / "argv.txt"
    exe = _exe(tmp_path, f'for x in "$@"; do echo "$x"; done > "{log}"\n' + _verdict_arg() +
               '\necho \'{"choice": "ml_gsc", "reasons": []}\' > "$V"')
    c = ctx(probe_clip="/x/clip.mkv", probe_camera_hz="60", probe_margin="0.8", probe_force="true", probe_timeout_s="7",
            net_topk="0", gsc_onnx="/e/g.onnx")
    assert common.run_probe(c, bundle, exe=exe)["choice"] == "ml_gsc"
    a = log.read_text().splitlines()
    for k, v in (("--clip", "/x/clip.mkv"), ("--camera-hz", "60"), ("--margin", "0.8"), ("--force", "1"), ("--timeout-s", "7"),
                 ("--net-topk", "0"), ("--gsc-onnx", "/e/g.onnx"), ("--bundle", bundle), ("--require-node-params", "1")):
        assert a[a.index(k) + 1] == v
    c = ctx(probe_clip="models/probe/c.mkv")                     # a relative clip is the repo's
    common.run_probe(c, bundle, exe=exe)
    a = log.read_text().splitlines()
    assert a[a.index("--clip") + 1] == os.path.join(REPO, "models/probe/c.mkv")


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_run_probe_times_the_form_that_runs(common, tmp_path):
    """ml_gsc_combined:=true (ml_gsc_node, one process) -> mode_probe --form one; unset / false -> --form two"""
    bundle = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    log = tmp_path / "argv.txt"
    exe = _exe(tmp_path, f'for x in "$@"; do echo "$x"; done > "{log}"\n' + _verdict_arg() +
               '\necho \'{"choice": "ml_gsc", "reasons": []}\' > "$V"')
    for given, want in (({}, "two"), (dict(ml_gsc_combined="false"), "two"), (dict(ml_gsc_combined="true"), "one")):
        common.run_probe(ctx(**given), bundle, exe=exe)
        a = log.read_text().splitlines()
        assert a[a.index("--form") + 1] == want


def test_the_verdict_says_which_form_ran_and_which_was_timed(common, capsys):
    class P(FakeProbe):
        def __call__(self, context, bundle):
            v = super().__call__(context, bundle)
            v["inputs"] = dict(form="one process (ml_gsc_node: the main net and GSC in one CUDA context, two streams)")
            return v
    det, gsc, mode, bundle = common.mode_and_bundle(ctx(ml_gsc_combined="true"), probe=P("ml_gsc"))
    assert mode == "ml_gsc"                                            # the switch is the process layout, never the mode
    b = _b(bundle)["mode_probe"]
    assert b["form_run"].startswith("one process") and b["form_timed"].startswith("one process")
    assert "timed as one process" in capsys.readouterr().out


class _Rec:                                   # launch_ros Node stand-in that keeps its arguments
    made = []

    def __init__(self, *a, **k):
        _Rec.made.append(k)


def test_combined_is_ignored_outside_ml_gsc(common, monkeypatch, capsys):
    """ml_gsc_combined is ml_gsc's process layout: with another graph (v3_gsc, or no GSC) it is a console note, not an abort, so a
    drone default of true never blocks detector_mode:=v3 / v3_gsc"""
    monkeypatch.setattr(common, "Node", _Rec)
    for c, det, gsc in ((ctx(ml_gsc_combined="true", detector_mode="v3_gsc"), "cpp", True), (ctx(ml_gsc_combined="true"), "learned", False)):
        _Rec.made.clear()
        common.gate_nodes(c, "/b.json", det, gsc, {})
        assert _Rec.made and all(k.get("executable") != "ml_gsc_node" for k in _Rec.made)
        assert "ignored" in capsys.readouterr().out


def test_combined_runs_ml_gsc_node_with_green_sms(common, monkeypatch):
    monkeypatch.setattr(common, "Node", _Rec)
    _Rec.made.clear()
    common.gate_nodes(ctx(ml_gsc_combined="true", gsc_green_sms="8"), "/b.json", "learned", True, {})
    assert [k["executable"] for k in _Rec.made] == ["ml_gsc_node"]
    assert any(d.get("gsc_green_sms") == 8 for d in _Rec.made[0]["parameters"] if isinstance(d, dict))


def test_green_sms_is_one_process_only_and_recorded(common, capsys):
    with pytest.raises(RuntimeError, match="gsc_green_sms"):
        common.mode_and_bundle(ctx(gsc_green_sms="8"), probe=FakeProbe("ml_gsc"))
    with pytest.raises(RuntimeError, match="gsc_green_sms"):
        common.mode_and_bundle(ctx(ml_gsc_combined="true", gsc_green_sms="-1"), probe=FakeProbe("ml_gsc"))
    for kw, one, sms in ((dict(), False, 0), (dict(ml_gsc_combined="true", gsc_green_sms="8"), True, 8)):
        for probe in ("true", "false"):                  # the form is in the bundle with or without the self-check
            det, gsc, mode, bundle = common.mode_and_bundle(ctx(probe=probe, **kw), probe=FakeProbe("ml_gsc"))
            f = _b(bundle)["ml_gsc_form"]
            assert f["combined"] is one and f["gsc_green_sms"] == sms and f["form_run"].startswith("one" if one else "two")
            if probe == "true":
                assert _b(bundle)["mode_probe"]["gsc_green_sms"] == sms
    assert "ml_gsc runs as one process (ml_gsc_node), green context 8 SMs" in capsys.readouterr().out
    det, gsc, mode, bundle = common.mode_and_bundle(ctx(detector_mode="v3_gsc", ml_gsc_combined="true"), probe=FakeProbe("ml_gsc"))
    assert "ml_gsc_form" not in _b(bundle)                # not ml_gsc: no form record


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_run_probe_passes_green_sms(common, tmp_path):
    bundle = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    log = tmp_path / "argv.txt"
    exe = _exe(tmp_path, f'for x in "$@"; do echo "$x"; done > "{log}"\n' + _verdict_arg() +
               '\necho \'{"choice": "ml_gsc", "reasons": []}\' > "$V"')
    common.run_probe(ctx(ml_gsc_combined="true", gsc_green_sms="8"), bundle, exe=exe)
    a = log.read_text().splitlines()
    assert a[a.index("--gsc-green-sms") + 1] == "8"
    common.run_probe(ctx(ml_gsc_combined="true"), bundle, exe=exe)
    assert "--gsc-green-sms" not in log.read_text().splitlines()


def test_ml_gsc_one_process_is_every_launch_default():
    """Neel 2026-11-23: the default detector is ml_gsc again ("ML GSC not v3"; v3_gsc was the default for a few hours that day), as one
    process with GSC on qb INT8, in every launch file with a mode (drone, gazebo, replay); each launch file notes the typed arguments first (given_arguments) for the run yaml's launch:"""
    launch = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch")
    common_src = open(COMMON, encoding="utf-8").read()
    assert 'DEFAULT_MODE = "ml_gsc"' in common_src and 'DEFAULT_COMBINED = "true"' in common_src
    assert 'def mode_arguments(default_mode=DEFAULT_MODE, default_probe="false", default_combined=DEFAULT_COMBINED):' in common_src
    for n in ("drone.launch.py", "replay.launch.py", "gazebo.launch.py"):
        src = open(os.path.join(launch, n), encoding="utf-8").read()
        assert "default_mode=" not in src and "default_combined=" not in src, n
        assert "LaunchDescription(common.given_arguments() + " in src, n


def _gsc_params(made):
    return {k: v for d in made["parameters"] if isinstance(d, dict) for k, v in d.items()}


def test_gsc_runs_qb_int8_in_every_form_and_records_it(common, monkeypatch, capsys):
    """qb INT8 is the GSC default in EVERY form (Neel 2026-11-17: one process, two processes, v3_gsc); gsc_onnx:= wins; the bundle's
    ml_gsc_form names the files"""
    monkeypatch.setattr(common, "Node", _Rec)
    for kw, detector in ((dict(ml_gsc_combined="true"), "learned"), (dict(), "learned"), (dict(), "cpp")):
        _Rec.made.clear()
        common.gate_nodes(ctx(**kw), "/b.json", detector, True, {})
        gsc = [m for m in _Rec.made if m.get("executable") in ("ml_gsc_node", "gsc_node")]
        assert gsc, (kw, detector)
        p = _gsc_params(gsc[-1])
        assert p["gsc_onnx"] == common.GSC_DEFAULT_ONNX and p["gsc_engine"] == common.GSC_DEFAULT_ENGINE, (kw, detector)
        assert "qb_int8" in p["gsc_onnx"] and p["gsc_engine"].endswith("qb_int8.int8.engine")
    _Rec.made.clear()
    common.gate_nodes(ctx(ml_gsc_combined="true", gsc_onnx="/x.onnx"), "/b.json", "learned", True, {})
    p = _gsc_params(_Rec.made[0])
    assert p["gsc_onnx"] == "/x.onnx" and p["gsc_engine"] == ""       # the engine beside it: gsc_node derives it
    for kw in (dict(ml_gsc_combined="true"), dict()):
        det, gsc, mode, bundle = common.mode_and_bundle(ctx(probe="false", **kw), probe=FakeProbe("ml_gsc"))
        f = _b(bundle)["ml_gsc_form"]
        assert common.GSC_DEFAULT_ONNX in f["gsc_onnx"] and f["obsolete"] is False


def test_fp16_gsc_is_obsolete_loudly(common, capsys):
    """E2 L FP16 still runs when selected, but the launch prints the OBSOLETE warning and ml_gsc_form records obsolete: true"""
    fp16 = "models/learned/gsc_e2l_640x384.onnx"
    assert common.gsc_obsolete_warning(ctx(gsc_onnx=fp16)) is True
    assert "OBSOLETE GSC model: gsc_e2l_640x384 FP16, superseded by qb INT8 (Neel 2026-11-17)" in capsys.readouterr().out
    assert common.gsc_obsolete_warning(ctx()) is False and capsys.readouterr().out == ""
    assert common.form_record(ctx(gsc_onnx=fp16))["obsolete"] is True


def test_cuda_graph_defaults_on_reaches_both_nets_the_probe_and_the_record(common, monkeypatch, tmp_path):
    """cuda_graph:= (default true, 2026-11-12): both nets' TensorRT launches as one captured CUDA graph; the main-net node and GSC get
    the parameter in both forms, the self-check gets --cuda-graph, the bundle's ml_gsc_form records it; false turns it off; a bad
    value is refused; it is a run-yaml launch key"""
    sys.path.insert(0, os.path.join(REPO, "onboard"))
    from seqlib.launch_keys import LAUNCH_KEYS
    assert LAUNCH_KEYS["cuda_graph"] == "bool"
    monkeypatch.setattr(common, "Node", _Rec)
    for kw, on in ((dict(), True), (dict(cuda_graph="false"), False)):
        for one in ("true", "false"):
            _Rec.made.clear()
            common.gate_nodes(ctx(ml_gsc_combined=one, **kw), "/b.json", "learned", True, {})
            for k in _Rec.made:
                p = {kk: v for d in k.get("parameters", []) if isinstance(d, dict) for kk, v in d.items()}
                assert p.get("cuda_graph") is on, (k.get("executable"), p.get("cuda_graph"))
        det, gsc, mode, bundle = common.mode_and_bundle(ctx(probe="false", **kw), probe=FakeProbe("ml_gsc"))
        assert _b(bundle)["ml_gsc_form"]["cuda_graph"] is on
    with pytest.raises(RuntimeError, match="cuda_graph"):
        common.cuda_graph(ctx(cuda_graph="maybe"))


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_run_probe_passes_cuda_graph(common, tmp_path):
    bundle = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    log = tmp_path / "argv.txt"
    exe = _exe(tmp_path, f'for x in "$@"; do echo "$x"; done > "{log}"\n' + _verdict_arg() +
               '\necho \'{"choice": "ml_gsc", "reasons": []}\' > "$V"')
    for kw, want in ((dict(), "1"), (dict(cuda_graph="false"), "0")):
        common.run_probe(ctx(**kw), bundle, exe=exe)
        a = log.read_text().splitlines()
        assert a[a.index("--cuda-graph") + 1] == want


# ---------------------------------------------------------------- one file controls a flight: a run yaml's `launch:` (2026-11-12)
def _yaml(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def _typed(common, c, *names):
    """the launch's given_arguments(): which arguments the command line typed (bundle and args are declared first, always seen)"""
    common._GIVEN[id(c)] = set(names) | {"bundle", "args"}
    common._LAYERS.pop(id(c), None)
    return c


def test_profile_launch_section_sets_the_mode_and_the_bundle_records_it(common, tmp_path, capsys):
    prof = _yaml(tmp_path, "prof.yaml", "law: hover\nlaunch:\n  detector_mode: v3_gsc\n  gsc_policy: owner\n  probe: false\n")
    c = _typed(common, ctx(args=f"--drone gollum --profile {prof}", gsc_policy=""), "args")
    det, gsc, mode, bundle = common.mode_and_bundle(c, probe=FakeProbe("ml_gsc"))
    assert (det, gsc, mode) == ("cpp", True, "v3_gsc")
    rec = _b(bundle)["launch_settings"]
    assert rec["detector_mode"] == dict(value="v3_gsc", source=f"{prof} (profile)")
    assert rec["gsc_policy"]["value"] == "owner" and rec["probe"]["value"] == "false"
    assert rec["net_engine"]["source"] == "launch default"
    assert common._arg(c, "gsc_policy") == "owner"
    assert "from the run yaml" in capsys.readouterr().out


def test_a_typed_argument_beats_the_run_yaml(common, tmp_path):
    prof = _yaml(tmp_path, "prof.yaml", "launch:\n  detector_mode: v3\n")
    c = _typed(common, ctx(args=f"--drone gollum --profile {prof}", probe="false"), "args", "detector_mode")
    det, gsc, mode, bundle = common.mode_and_bundle(c, probe=FakeProbe("ml_gsc"))
    assert mode == "ml_gsc"
    assert _b(bundle)["launch_settings"]["detector_mode"] == dict(value="ml_gsc", source="command line")


def test_the_run_config_beats_the_profile_and_the_default_is_last(common, tmp_path):
    prof = _yaml(tmp_path, "prof.yaml", "launch:\n  detector_mode: v3\n  ml_gsc_combined: false\n")
    rc = _yaml(tmp_path, "rc.yaml", "launch:\n  detector_mode: v3_gsc\n")
    c = _typed(common, ctx(args=f"--drone gollum --profile {prof} --run-config {rc}", ml_gsc_combined="true"), "args")
    assert common._arg(c, "detector_mode") == "v3_gsc"
    assert common._arg(c, "ml_gsc_combined") == "false"            # only the profile says it
    c2 = _typed(common, ctx(args="--drone gollum", ml_gsc_combined="true", detector_mode=common.DEFAULT_MODE), "args")   # ctx() itself declares ml_gsc, for the probe tests
    assert common._arg(c2, "detector_mode") == "ml_gsc" and common._arg(c2, "ml_gsc_combined") == "true"   # the launch defaults


def test_a_given_bundle_supplies_its_profile(common, tmp_path):
    prof = _yaml(tmp_path, "prof.yaml", "launch:\n  detector_mode: v3\n")
    b = tmp_path / "given.json"
    b.write_text(json.dumps(dict(argv=["--drone", "gollum", "--profile", prof, "--gate-detector", "V3", "--gate-map-preset", "none"],
                                 vision=dict(map_mode=True, detector=dict(mode="V3")))))
    c = _typed(common, ctx(bundle=str(b), args=""), "bundle")
    det, gsc, mode, bundle = common.mode_and_bundle(c, probe=FakeProbe("ml_gsc"))
    assert mode == "v3" and bundle != str(b)                        # the given bundle is not touched: a copy records the settings
    assert _b(bundle)["launch_settings"]["detector_mode"]["source"] == f"{prof} (profile)"
    assert "launch_settings" not in _b(str(b))


def _seq_args():
    """start_sequence's parser (onboard/seqlib/args.py), on the paths the tests' runner gives it"""
    for d in ("flight_client", "onboard", os.path.join("onboard", "msp")):
        if os.path.join(REPO, d) not in sys.path:
            sys.path.insert(0, os.path.join(REPO, d))
    from seqlib import args as seq_args
    return seq_args


def test_bad_launch_keys_are_refused_by_the_launch_and_the_parser(common, tmp_path):
    seq_args = _seq_args()
    for i, (text, why) in enumerate((("launch:\n  detector_mod: ml_gsc\n", "unknown key 'detector_mod'"),
                                     ("launch:\n  ml_gsc_combined: yes please\n", "is a switch"),
                                     ("launch:\n  detector_mode: auto\n", "is not one of"),
                                     ("launch:\n  gsc_green_sms: 8.5\n", "is an integer"),
                                     ("launch: [detector_mode]\n", "must be a mapping"))):
        prof = _yaml(tmp_path, f"bad{i}.yaml", text)
        c = _typed(common, ctx(args=f"--drone gollum --profile {prof}"), "args")
        with pytest.raises(RuntimeError, match=why):
            common._arg(c, "detector_mode")
        with pytest.raises(seq_args.ConfigError, match=why):
            seq_args.run_layer(prof, seq_args.build_parser())


def test_the_parser_takes_a_launch_section_and_flies_nothing_from_it(tmp_path):
    seq_args = _seq_args()
    prof = _yaml(tmp_path, "ok.yaml", "law: hover\nlaunch:\n  detector_mode: ml_gsc\n  gsc_onnx: models/learned/x.onnx\n  probe: true\n")
    vals, prm, label = seq_args.run_layer(prof, seq_args.build_parser())
    assert vals == {"law": "hover"} and prm == {}


def test_no_profile_of_the_tree_resolves_differently():
    """the launch: section is new and no runs/*.yaml carries one, so every profile resolves as before (the 2026-11-11 owner profiles
    unchanged); each still passes the check"""
    sys.path.insert(0, os.path.join(REPO, "onboard"))
    import glob
    import yaml
    from seqlib import launch_keys
    for p in glob.glob(os.path.join(REPO, "runs", "**", "*.yaml"), recursive=True):
        if os.sep + "planned" + os.sep in p:                # the planned run files (2026-11-20) are launch files: they carry `launch:`
            continue
        cfg = yaml.safe_load(open(p, encoding="utf-8")) or {}
        if isinstance(cfg, dict):
            assert "launch" not in cfg, p
            launch_keys.check_section(p, cfg.get("launch"))


# ---- V3's GPU stages: v3_cuda:=true runs on the GPU or the launch aborts (Neel 2026-11-17), the facts in launch_settings ----
STUB = dict(v3_gpu_built=False, cuda_device=False, v3_cuda=True, v3_cuda_active=False, status="cuda: not built",
            error="v3_cuda:=true but this build has no V3 GPU stages (aigp_core configured with -DAIGP_CORE_CUDA=OFF: the CPU stub)")
GPU = dict(v3_gpu_built=True, cuda_device=True, v3_cuda_active=True, status="cuda: Orin (sm_87)", error="", v3_threads_auto=4,
           hardware_concurrency=8)


def test_a_stub_build_with_v3_cuda_aborts_the_launch(common):
    for mode in ("v3", "v3_gsc"):
        with pytest.raises(RuntimeError, match="v3_cuda:=true but V3's GPU stages cannot run here.*CPU stub"):
            common.mode_and_bundle(ctx(detector_mode=mode, v3_cuda="true"), probe=FakeProbe("ml_gsc"), v3_info=lambda want: dict(STUB))
    nodev = dict(GPU, cuda_device=False, v3_cuda_active=False, error="no CUDA device came up")
    with pytest.raises(RuntimeError, match="no CUDA device"):
        common.mode_and_bundle(ctx(detector_mode="v3_gsc", v3_cuda="true"), probe=FakeProbe("ml_gsc"), v3_info=lambda want: nodev)


def test_v3_gpu_facts_are_recorded_in_launch_settings(common, capsys):
    c = _typed(common, ctx(detector_mode="v3_gsc", v3_cuda="true"), "detector_mode", "v3_cuda")
    d, g, m, bundle = common.mode_and_bundle(c, v3_info=lambda want: dict(GPU, v3_cuda=want))
    rec = _b(bundle)["launch_settings"]
    assert rec["v3_gpu_built"]["value"] == "yes" and rec["v3_cuda_active"]["value"] == "yes" and rec["v3_threads"]["value"] == "4"
    assert "V3 GPU built: yes; v3_cuda active: yes; V3 pool threads 4" in capsys.readouterr().out
    c = _typed(common, ctx(detector_mode="v3_gsc", v3_cuda="false"), "detector_mode")      # a stub build with v3_cuda off: runs, says so
    d, g, m, bundle = common.mode_and_bundle(c, v3_info=lambda want: dict(STUB, v3_cuda=want, error=""))
    rec = _b(bundle)["launch_settings"]
    assert rec["v3_gpu_built"]["value"] == "no" and rec["v3_cuda_active"]["value"] == "no"


def test_ml_gsc_does_not_ask_about_v3(common):
    def boom(want):
        raise AssertionError("V3's GPU was checked for a mode V3 does not run in")
    common.mode_and_bundle(ctx(v3_cuda="true"), probe=FakeProbe("ml_gsc"), v3_info=boom)


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_v3_gpu_info_reads_mode_probe(common, tmp_path):
    stub = _exe(tmp_path, "echo '" + json.dumps(STUB) + "'; exit 3")                   # mode_probe --v3-gpu-info 1 on a stub build
    v = common._real_v3_gpu_info(True, exe=stub)
    assert v["v3_gpu_built"] is False and v["error"]
    with pytest.raises(RuntimeError, match="CPU stub"):
        common.v3_gpu_check(ctx(detector_mode="v3", v3_cuda="true"), info=lambda want: common._real_v3_gpu_info(want, exe=stub))
    v = common._real_v3_gpu_info(True, exe=str(tmp_path / "missing"))                       # no probe to ask: v3_cuda:=true cannot be checked
    assert v["v3_gpu_built"] is None
    with pytest.raises(RuntimeError, match="no mode_probe"):
        common.v3_gpu_check(ctx(detector_mode="v3", v3_cuda="true"), info=lambda want: common._real_v3_gpu_info(want, exe=str(tmp_path / "missing")))
    assert common.v3_gpu_check(ctx(detector_mode="v3", v3_cuda="false"),
                               info=lambda want: common._real_v3_gpu_info(want, exe=str(tmp_path / "missing")))["v3_gpu_built"]["value"] == "unknown"


# ---- the frame deadline (Neel 2026-11-17: 33.3 ms for every detector type and combination) and fuse_on_arrival ----
def _params(made):
    return {k: v for d in made.get("parameters", []) if isinstance(d, dict) for k, v in d.items()}


def test_frame_deadline_reaches_every_detector_node_gsc_the_estimator_the_probe_and_the_record(common, monkeypatch, tmp_path):
    """frame_deadline_ms (default 33.3, 0 off) is a node parameter of every gate node in every mode and form (vision_node, ml_vision_node,
    ml_gsc_node, gsc_node) and of the estimator (its start-up window check, beside fuse_on_arrival, default true); a run yaml's
    launch: sets it and launch_settings records where it came from; the self-check gets --frame-deadline-ms; bad values are refused"""
    sys.path.insert(0, os.path.join(REPO, "onboard"))
    from seqlib.launch_keys import LAUNCH_KEYS
    assert LAUNCH_KEYS["frame_deadline_ms"] == "float" and LAUNCH_KEYS["fuse_on_arrival"] == "bool"
    monkeypatch.setattr(common, "Node", _Rec)
    for kw, want in ((dict(), 33.3), (dict(frame_deadline_ms="0"), 0.0), (dict(frame_deadline_ms="20"), 20.0)):
        for det, gsc, one in (("cpp", False, "false"), ("cpp", True, "false"), ("learned", True, "true"), ("learned", True, "false")):
            _Rec.made.clear()
            common.gate_nodes(ctx(ml_gsc_combined=one, **kw), "/b.json", det, gsc, {})
            exes = [m["executable"] for m in _Rec.made]
            assert exes, (det, gsc, one)
            for m in _Rec.made:
                assert _params(m).get("frame_deadline_ms") == want, (m["executable"], kw)
        _Rec.made.clear()
        for x in common.stack("/b.json", ctx(sink="aigplog", **kw)):
            pass
        est = [m for m in _Rec.made if m.get("executable") == "estimator_node"]
        assert est and _params(est[0])["frame_deadline_ms"] == want and _params(est[0])["fuse_on_arrival"] is True
    _Rec.made.clear()
    common.stack("/b.json", ctx(sink="aigplog", fuse_on_arrival="false"))
    assert _params([m for m in _Rec.made if m.get("executable") == "estimator_node"][0])["fuse_on_arrival"] is False
    for bad in ("-1", "fast", "nan", "inf", "5000"):
        with pytest.raises(RuntimeError, match="frame_deadline_ms"):
            common.frame_deadline_ms(ctx(frame_deadline_ms=bad))
    with pytest.raises(RuntimeError, match="fuse_on_arrival"):
        common.fuse_on_arrival(ctx(fuse_on_arrival="maybe"))
    # a run yaml's launch: sets it, the bundle's launch_settings says so
    prof = _yaml(tmp_path, "prof.yaml", "launch:\n  frame_deadline_ms: 25\n  fuse_on_arrival: false\n")
    c = _typed(common, ctx(args=f"--drone gollum --profile {prof}", probe="false", frame_deadline_ms="33.3", fuse_on_arrival="true"), "args")
    assert common.frame_deadline_ms(c) == 25.0 and common.fuse_on_arrival(c) is False
    det, gsc, mode, bundle = common.mode_and_bundle(c, probe=FakeProbe("ml_gsc"))
    rec = _b(bundle)["launch_settings"]
    assert float(rec["frame_deadline_ms"]["value"]) == 25.0 and rec["frame_deadline_ms"]["source"] == f"{prof} (profile)"
    assert rec["fuse_on_arrival"]["source"] == f"{prof} (profile)"
    c2 = _typed(common, ctx(args="--drone gollum", probe="false", frame_deadline_ms="33.3", fuse_on_arrival="true"), "args")
    det, gsc, mode, bundle = common.mode_and_bundle(c2, probe=FakeProbe("ml_gsc"))
    assert _b(bundle)["launch_settings"]["frame_deadline_ms"] == dict(value="33.3", source="launch default")


@pytest.mark.skipif(sys.platform.startswith("win"), reason="POSIX shell fake probe")
def test_run_probe_passes_the_frame_deadline(common, tmp_path):
    bundle = common._make_bundle(common._with_mode_opts(["--drone", "gollum"], "ml_gsc"))
    log = tmp_path / "argv.txt"
    exe = _exe(tmp_path, f'for x in "$@"; do echo "$x"; done > "{log}"\n' + _verdict_arg() +
               '\necho \'{"choice": "ml_gsc", "reasons": []}\' > "$V"')
    for kw, want in ((dict(), "33.3"), (dict(frame_deadline_ms="0"), "0"), (dict(frame_deadline_ms="12.5"), "12.5")):
        common.run_probe(ctx(**kw), bundle, exe=exe)
        a = log.read_text().splitlines()
        assert a[a.index("--frame-deadline-ms") + 1] == want


def test_a_missing_engine_refuses_the_drone_launch_with_the_build_command(common, tmp_path):
    b = tmp_path / "b.json"
    b.write_text(json.dumps({"launch_settings": {"model.gsc_engine": {"value": "/m/g.engine", "missing": True},
                                                 "model.main_net_engine": {"value": "/m/n.engine", "sha256": "ab"}}}))
    with pytest.raises(RuntimeError) as e:
        common.refuse_missing_engines(str(b))
    assert "/m/g.engine is not there" in str(e.value) and "onboard/net_engine.py build models/learned/gsc_e2l_640x384.qb_int8.onnx" in str(e.value)
    assert "n.engine" not in str(e.value)
    b.write_text(json.dumps({"launch_settings": {"model.gsc_engine": {"value": "/m/g.engine", "sha256": "ab"}}}))
    common.refuse_missing_engines(str(b))                 # nothing missing: no refusal


PROBE_SRC = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "src", "mode_probe.cpp")


def test_the_probe_times_every_mode_concurrently():
    """mode_probe --mode (2026-11-23): v3_gsc is V3 (--role v3, vision_node's FrameDriver with its v3_cuda / v3_classical_thread)
    beside GSC (--role gsc) as two processes, released on the same presented frames; v3 is V3 alone (no GSC child, no GSC check);
    ml_gsc is unchanged and stays the default, so the launch's own call (no --mode) still times ml_gsc"""
    src = open(PROBE_SRC, encoding="utf-8").read()
    assert 'const std::string mode = arg(a, "--mode", "ml_gsc");' in src
    assert 'int run_v3(const Args& a)' in src and 'role == "v3" ? run_v3(a)' in src
    assert '(r == 0 ? (v3p ? "v3" : "main") : "gsc")' in src           # the primary's role, GSC's beside it: two children, one clip
    assert 'r < (one || !has_gsc ? 1 : 2)' in src and 'if (!has_gsc) ctl->ready[1].store(1);' in src
    assert 'usage: --form one is ml_gsc_node\'s (ml_gsc only)' in src  # the V3 modes run two processes, as the live graph
    assert '{"--v3-cuda", "gate_detector", "v3_cuda"}' in src and '{"--v3-classical-thread", "gate_detector", "v3_classical_thread"}' in src
    assert 'decide(dd, th, reasons, passed, prim, has_gsc)' in src     # the same checks, the primary in place of the main net
    assert '{"mode", jstr(mode)}' in src and '{"pass", jbool(pass)}' in src
    assert 'const std::string choice = mode == "ml_gsc" ? (pass ? "ml_gsc" : "v3_gsc")' in src   # ml_gsc's verdict words unchanged for the launch
    assert '" mode " << mode' in src                                    # the cache key holds the mode
    # 2026-12-06 (Neel): ml is the main net alone (--role main, no GSC child); v1pv2_gsc is V1pV2 (--role v3: the same FrameDriver, its
    # bundle without the V3 arms) beside GSC, and a classical bundle made with the other --gate-detector is refused
    assert 'mode == "v3_gsc" || mode == "v3" || mode == "v1pv2_gsc"' in src and 'mode != "v3" && mode != "ml"' in src
    assert 'mode == "v1pv2_gsc" ? "V1pV2" : "V3"' in src and 'it was made with --gate-detector' in src
    assert 'ml_gsc | v3_gsc | v3 | ml | v1pv2_gsc' in src


def test_the_launch_still_probes_ml_gsc_only(common, tmp_path):
    """the launch passes no --mode (mode_probe's default is ml_gsc) and never probes v3_gsc / v3: unchanged by the all-modes timing"""
    exe = tmp_path / "mode_probe"
    log = tmp_path / "argv.txt"
    exe.write_text("#!/bin/sh\nprintf '%s\n' \"$@\" > " + str(log) + "\necho '{\"choice\": \"ml_gsc\", \"reasons\": []}'\n")
    exe.chmod(0o755)
    clip = tmp_path / "clip.mkv"
    clip.write_text("")
    bundle = tmp_path / "b.json"
    bundle.write_text("{}")
    common.run_probe(ctx(probe_clip=str(clip)), str(bundle), exe=str(exe))
    assert "--mode" not in log.read_text().splitlines()
