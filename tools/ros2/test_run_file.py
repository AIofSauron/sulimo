"""ONE run file fully determines a run (onboard/seqlib/run_file.py, tools/ros2/bundle.py, aigp_launch_common.py; 2026-11-20).

What is tested:
  * the tables: every launch default of run_file.LAUNCH_DEFAULTS is the default the launch files declare; every node parameter of
    run_file.NODE_PARAMS is read by its node through BundleParams (and every one the nodes read is in the table), so a parameter
    cannot be added to a node and forgotten in the record
  * the planned run files under runs/planned/ resolve (every launch argument and node parameter explicit, each with its source), a typed
    argument and `override:=` are listed under overrides, a parameter set twice is refused
  * the bundle holds the run file's CONTENT; resolved_run.json round-trips: launching from it gives the same bundle, key for key
  * a node launched from a bundle with a parameter MISSING refuses to start (needs the built workspace; skipped without it)

    python3 -m pytest -q tools/ros2/test_run_file.py
"""
import glob
import json
import os
import re
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from seqlib import run_file as rf  # noqa: E402

SRC = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "src")
LAUNCH = os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch")
PLANNED = sorted(glob.glob(os.path.join(REPO, "runs", "planned", "*.yaml")))
NODE_FILES = {"estimator": "estimator_node.cpp", "fc_link": "fc_link_node.cpp", "gate_detector": "gate_detector_node.cpp",
              "image_source": "image_source_node.cpp", "gsc": "gsc_node.cpp", "ml_gsc": "ml_gsc_node.cpp", "logger": "logger_node.cpp"}
GET_RE = re.compile(r"\bbp_?(?:->|\.)get<[^>]+>\(\s*\"([A-Za-z0-9_]+)\"|\bstride_top\(\s*\"([A-Za-z0-9_]+)\"")


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def test_node_params_table_is_what_the_nodes_read():
    for node, fname in NODE_FILES.items():
        got = {a or b for a, b in GET_RE.findall(_read(os.path.join(SRC, fname)))}
        assert got == set(rf.NODE_PARAMS[node]), (node, sorted(got ^ set(rf.NODE_PARAMS[node])))
    # every node of the table has a source file, and a node that is in no table reads no parameter through the bundle
    assert set(NODE_FILES) == set(rf.NODE_PARAMS)
    for f in glob.glob(os.path.join(SRC, "*.cpp")):
        if os.path.basename(f) not in NODE_FILES.values():
            assert not GET_RE.search(_read(f)), f


def test_launch_defaults_are_the_launch_files_defaults():
    pytest.importorskip("launch")
    pytest.importorskip("ament_index_python")
    sys.path.insert(0, LAUNCH)
    import aigp_launch_common as common
    declared = {}
    for a in common.mode_arguments(default_probe="true") + common.gsc_arguments() + common.arguments():
        declared[a.name] = a.default_value[0].text if a.default_value else ""
    drone = _read(os.path.join(LAUNCH, "drone.launch.py"))
    for k in ("bag_on_drone", "bench_replay", "fly", "drone", "record_video", "verbose"):
        declared[k] = re.search(r'DeclareLaunchArgument\("%s", default_value="([^"]*)"' % k, drone).group(1)
    want = dict(rf.LAUNCH_DEFAULTS)
    want.update(rf.LAUNCH_FILE_DEFAULTS["drone"])
    for k, v in want.items():
        if k in declared:
            assert declared[k] == v, (k, declared[k], v)
    assert not [k for k in declared if k not in want and k not in ("run", "override", "bundle", "args")], \
        "a launch argument the run's record does not list"


@pytest.mark.parametrize("path", PLANNED, ids=os.path.basename)
def test_planned_files_resolve_with_every_setting_explicit(path):
    name = os.path.relpath(path, REPO).replace(os.sep, "/")
    pl = rf.plan(run=name, launch="drone")
    assert set(pl["launch_args"]) == set(rf.LAUNCH_DEFAULTS)
    assert set(pl["node_params"]) == set(rf.NODE_PARAMS)
    for node, params in pl["node_params"].items():
        assert set(params) == set(rf.NODE_PARAMS[node])
    assert pl["launch_args"]["detector_mode"][1].startswith("runs/planned/")      # the file, not a default
    assert pl["ros"]["domain_id"] == 0 and pl["ros"]["fastdds_profile"] == "local"           # the drone's graph stays on the drone
    assert pl["ros"]["fastdds_profile_file"] == rf.LOCAL_PROFILE_FILE and len(pl["ros"]["fastdds_profile_sha256"]) == 64
    assert pl["overrides"] == []
    layers = pl["run"]["layers"]
    assert layers[-1]["label"].startswith("runs/planned/") and layers[-1]["content"] == _read(path)
    import yaml
    drone = (yaml.safe_load(_read(path)) or {}).get("drone")
    assert drone in ("gollum", "gimli", "frodo", "bilbo", "legolas")
    assert pl["argv"][:2] == ["--drone", drone] and "--run-file" in pl["argv"]


def test_a_typed_argument_and_an_override_are_listed_with_their_source():
    pl = rf.plan(run="runs/planned/ml_gsc.yaml", launch="drone", typed={"probe": "false", "frame_deadline_ms": "33.3"},
                 override=["gsc.gsc_max_hz=20"])
    keys = {o["key"]: o for o in pl["overrides"]}
    assert set(keys) == {"launch.probe", "node_params.gsc.gsc_max_hz"}          # frame_deadline_ms typed as it already is: no override
    assert keys["launch.probe"]["was"] == "true" and keys["launch.probe"]["source"] == "command line"
    assert pl["node_params"]["gsc"]["gsc_max_hz"] == 20.0
    assert pl["launch_args"]["probe"] == ("false", "command line")
    with pytest.raises(rf.RunFileError):
        rf.plan(run="runs/planned/ml_gsc.yaml", override=["gsc.nonsense=1"])


def test_a_parameter_set_by_a_launch_argument_and_node_params_is_refused(tmp_path):
    f = tmp_path / "x.yaml"
    f.write_text("drone: gollum\nprofile: course_0185\nlaunch:\n  detector_mode: ml_gsc\n  gsc_policy: owner\nnode_params:\n  gsc:\n    gsc_policy: frame\n")
    with pytest.raises(rf.RunFileError, match="set it once"):
        rf.plan(run=str(f))
    g = tmp_path / "y.yaml"
    g.write_text("profile: course_0185\n")
    with pytest.raises(rf.RunFileError, match="names its drone"):
        rf.plan(run=str(g))
    h = tmp_path / "z.yaml"
    h.write_text("drone: gollum\nnode_params:\n  gsc:\n    gsc_threads: many\n")
    with pytest.raises(rf.RunFileError):
        rf.plan(run=str(h))


def test_runs_path_never_looks_in_the_current_directory(tmp_path, monkeypatch):
    from seqlib import launch_keys
    (tmp_path / "course.yaml").write_text("x: 1\n")
    monkeypatch.chdir(tmp_path)
    assert launch_keys.runs_path("course", os.path.join(REPO, "runs")) == os.path.join(REPO, "runs", "course.yaml")
    assert launch_keys.runs_path("./course.yaml", os.path.join(REPO, "runs")) == str(tmp_path / "course.yaml")     # explicit: as written
    with pytest.raises(launch_keys.LaunchKeyError):
        launch_keys.runs_path("nothere", os.path.join(REPO, "runs"))


def test_a_run_resolves_from_any_working_directory(tmp_path, monkeypatch):
    """2.2: a repo-relative name with a slash in it (the detector mode's injected --run-config, a `profile:` or a
    `course_se3_table:` written as `runs/...` or `flight_client/...`) is resolved against the CURRENT directory, so a
    run that resolves at the repo root must resolve from wherever the field laptop stands."""
    from seqlib import launch_keys
    at_repo = rf.plan(run="planned/ml_gsc_course_tilt00_lap60")
    monkeypatch.chdir(tmp_path)
    assert rf.plan(run="planned/ml_gsc_course_tilt00_lap60")["argv"] == at_repo["argv"]
    name = "runs/detector/ml_main_net.yaml"
    assert launch_keys.runs_path(name, os.path.join(REPO, "runs")) == os.path.join(REPO, name)


DAY_ONE = "planned/ml_gsc_course_tilt00_lap60"
GIMLI_DUMP = "2026-12-10_1_race_am_off"


def test_a_typed_drone_flies_the_run_file_on_another_drone():
    """drone:=NAME (2026-12-08): the file's fc_dump names a dump of the FILE's drone, so it is cleared unless fc_dump:= is typed too"""
    base = rf.plan(run=DAY_ONE)
    assert rf.plan(run=DAY_ONE, typed={"drone": "gollum"})["argv"] == base["argv"]          # the file's own drone: nothing changes
    assert rf.plan(run=DAY_ONE, typed={"drone": ""})["argv"] == base["argv"]
    pl = rf.plan(run=DAY_ONE, typed={"drone": "gimli"})
    assert rf.opt_value(pl["argv"], "--drone") == "gimli" and rf.opt_value(pl["argv"], "--fc-dump") == ""
    assert [o["key"] for o in pl["overrides"]] == ["launch.drone"]
    assert "--dry-run" in pl["argv"] and pl["flight"]["fly"] is False                        # still dry without fly:=true
    pl = rf.plan(run=DAY_ONE, typed={"drone": "gimli", "fc_dump": GIMLI_DUMP})
    assert rf.opt_value(pl["argv"], "--drone") == "gimli" and rf.opt_value(pl["argv"], "--fc-dump") == GIMLI_DUMP


def test_a_launch_files_default_drone_overrides_nothing():
    """gazebo.launch.py declares drone:=gollum, the drone when args:= names none: a default, not a typed drone"""
    for run in (DAY_ONE, "planned/race16_25"):
        want = rf.plan(launch="other", run=run)["argv"]
        assert rf.plan(launch="other", run=run, declared={"drone": "gollum"}, default_drone="gollum")["argv"] == want
    pl = rf.plan(launch="other", args="--profile course", declared={"drone": "gollum"}, default_drone="gollum")
    assert rf.opt_value(pl["argv"], "--drone") == "gollum"


def test_a_typed_drone_is_never_ignored():
    assert rf.opt_value(rf.plan(args="--profile course", typed={"drone": "gimli"})["argv"], "--drone") == "gimli"
    with pytest.raises(rf.RunFileError, match="different drones"):
        rf.plan(args="--drone gollum --profile course", typed={"drone": "gimli"})


@pytest.mark.parametrize("typed, want", [
    ({"detector_mode": "ml_gsc", "ml_gsc_combined": "true"}, False),        # GSC is inside ml_gsc_node
    ({"detector_mode": "ml_gsc", "ml_gsc_combined": "false"}, True),
    ({"detector_mode": "v3_gsc"}, True),
    ({"detector_mode": "v3"}, False),
    ({"detector_mode": "none", "gsc": "true"}, False),                      # no mode: drone.launch.py starts no GSC, whatever gsc:= says
    ({"detector_mode": "", "gsc": "true"}, False),
])
def test_preflight_waits_only_for_a_gsc_process_that_is_started(typed, want):
    args = {k: (typed.get(k, v), "test") for k, v in rf.LAUNCH_DEFAULTS.items()}
    assert rf.gsc_process(args) is want


# ------------------------------------------------------------------------------- the drone's graph stays on the drone (Neel 2026-12-05)
def test_the_local_profile_is_localhost_only():
    """config/fastdds_local: builtin transports off; shared memory and UDPv4 whitelisted to 127.0.0.1; discovery by unicast to 127.0.0.1;
    no multicast locator anywhere (measured 2026-12-05 on the 0185 bench replay through drone.launch.py: every node's sockets on
    127.0.0.1 only, and a listener in another network namespace on the same domain heard nothing)"""
    import xml.etree.ElementTree as ET
    ns = {"p": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"}
    root = ET.parse(os.path.join(REPO, rf.LOCAL_PROFILE_FILE)).getroot()
    parts = root.findall("p:participant", ns)
    assert len(parts) == 1 and parts[0].get("is_default_profile") == "true"
    rtps = parts[0].find("p:rtps", ns)
    assert rtps.find("p:useBuiltinTransports", ns).text.strip() == "false"
    ids = [t.text.strip() for t in rtps.findall("p:userTransports/p:transport_id", ns)]
    kinds = {}
    for d in root.findall("p:transport_descriptors/p:transport_descriptor", ns):
        kinds[d.find("p:transport_id", ns).text.strip()] = d
    assert sorted(kinds[i].find("p:type", ns).text.strip() for i in ids) == ["SHM", "UDPv4"]
    for i in ids:
        d = kinds[i]
        if d.find("p:type", ns).text.strip() == "UDPv4":
            assert [a.text.strip() for a in d.findall("p:interfaceWhiteList/p:address", ns)] == ["127.0.0.1"]
    text = _read(os.path.join(REPO, rf.LOCAL_PROFILE_FILE))
    assert "multicast" not in text.lower().replace("no multicast", "")       # no multicast locator, only the comment's "no multicast"
    addrs = [a.text.strip() for a in rtps.iter("{%s}address" % ns["p"])]
    assert addrs and set(addrs) == {"127.0.0.1"}
    assert rf.local_profile_record()["fastdds_profile_sha256"] == __import__("hashlib").sha256(open(os.path.join(REPO, rf.LOCAL_PROFILE_FILE), "rb").read()).hexdigest()


def test_drone_and_look_are_always_local_and_a_simulator_keeps_its_own(tmp_path):
    for launch in ("drone", "look"):
        pl = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch=launch)
        assert pl["ros"]["fastdds_profile"] == "local" and "127.0.0.1" in pl["ros"]["transport"]
    # the same file in a simulator's launch: derived is what it was (shm with GSC, else none), so a sim's isolation is unchanged
    assert rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="gazebo")["ros"]["fastdds_profile"] == "shm"
    assert rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="replay", typed={"detector_mode": "ml"})["ros"]["fastdds_profile"] == "none"
    # a run file that asks the drone for the open transports is refused there (and accepted by a simulator)
    for prof in ("shm", "none"):
        f = tmp_path / f"{prof}.yaml"
        f.write_text(_read(os.path.join(REPO, "runs", "planned", "ml_gsc_course.yaml")).replace("fastdds_profile: derived", f"fastdds_profile: {prof}"))
        for launch in ("drone", "look"):
            with pytest.raises(rf.RunFileError, match="stays on the drone"):
                rf.plan(run=str(f), launch=launch)
        assert rf.plan(run=str(f), launch="gazebo")["ros"]["fastdds_profile"] == prof
    # a recorded bundle from before (ros: shm) is refused by the drone's launch: make it again
    pl = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="gazebo")
    old = dict(rf.sections_for_bundle(pl), argv=pl["argv"])
    with pytest.raises(rf.RunFileError, match="stays on the drone"):
        rf.plan(bundle=old, launch="drone")
    assert rf.plan(bundle=old, launch="gazebo")["ros"]["fastdds_profile"] == "shm"


# ------------------------------------------------------------------- dry by default: props on only with fly:=true typed (Neel 2026-12-05)
def test_the_drone_launch_is_a_dry_run_unless_fly_is_typed():
    pl = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="drone")
    assert rf.DRY_RUN_OPT in pl["argv"] and pl["flight"]["dry_run"] is True and pl["flight"]["fly"] is False
    assert pl["launch_args"]["fly"] == ("false", "launch default")
    pl = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="drone", typed={"fly": "true"})
    assert rf.DRY_RUN_OPT not in pl["argv"] and pl["flight"] == dict(fly=True, dry_run=False, source=pl["flight"]["source"])
    assert pl["launch_args"]["fly"] == ("true", "command line") and "PROPS ON" in pl["flight"]["source"]
    assert {"key": "launch.fly", "value": "true", "was": "false", "was_source": "launch default", "source": "command line"} in pl["overrides"]
    with pytest.raises(rf.RunFileError, match="true or false"):
        rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="drone", typed={"fly": "yes"})
    # args:= that says --dry-run with fly:=true contradicts itself
    with pytest.raises(rf.RunFileError, match="one or the other"):
        rf.plan(args="--drone gollum --profile course --dry-run", launch="drone", typed={"fly": "true"})
    # the launches that cannot arm a real FC: no flight form, and fly:= there is refused
    for launch in ("look", "gazebo", "replay"):
        pl = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch=launch)
        assert pl["flight"] is None and rf.DRY_RUN_OPT not in pl["argv"]
        with pytest.raises(rf.RunFileError, match="cannot arm"):
            rf.plan(run="runs/planned/ml_gsc_course.yaml", launch=launch, typed={"fly": "true"})
    # bundle.py with plain start_sequence options (the simulators' and tests' bundles): the options as given
    pl = rf.plan(args="--drone gollum --profile course", launch="drone", mode_default="")
    assert pl["flight"] is None and rf.DRY_RUN_OPT not in pl["argv"]
    with pytest.raises(rf.RunFileError, match="as given"):
        rf.plan(args="--drone gollum --profile course", launch="drone", mode_default="", typed={"fly": "true"})


def test_fly_and_dry_run_are_never_in_a_yaml(tmp_path):
    from seqlib import launch_keys
    assert launch_keys.NOT_IN_YAML == ("fly", "dry_run")
    try:
        from seqlib import args as sargs
        assert sargs.NOT_IN_YAML == launch_keys.NOT_IN_YAML               # the Python program's rule, the same two words
    except ImportError:
        pass
    for key in ("fly", "dry_run"):
        f = tmp_path / f"{key}.yaml"
        f.write_text(_read(os.path.join(REPO, "runs", "planned", "ml_gsc_course.yaml")).replace("launch:\n", f"launch:\n  {key}: true\n", 1))
        with pytest.raises(launch_keys.LaunchKeyError, match="may not be set in a yaml"):
            rf.plan(run=str(f), launch="drone")


def test_a_recorded_run_never_carries_fly_into_a_new_launch():
    flew = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="drone", typed={"fly": "true"})
    b = dict(rf.sections_for_bundle(flew), argv=flew["argv"], seq={"dry_run": False, "bench": False})
    again = rf.plan(bundle=b, launch="drone")                     # run:=<its resolved_run.json>, nothing typed: DRY
    assert again["flight"]["dry_run"] is True and rf.DRY_RUN_OPT in again["argv"]
    assert again["launch_args"]["fly"][0] == "false" and "never taken from a record" in again["launch_args"]["fly"][1]
    out = rf.apply_flight(json.loads(json.dumps(b)), again)
    assert out["seq"]["dry_run"] is True and out["flight"]["dry_run"] is True and rf.DRY_RUN_OPT in out["argv"]
    typed = rf.plan(bundle=b, launch="drone", typed={"fly": "true"})  # typed again: flies
    out = rf.apply_flight(json.loads(json.dumps(b)), typed)
    assert out["seq"]["dry_run"] is False and rf.DRY_RUN_OPT not in out["argv"]
    b["seq"]["bench"] = True                                        # start_sequence: --bench implies --dry-run, fly:=true or not
    assert rf.apply_flight(json.loads(json.dumps(b)), typed)["seq"]["dry_run"] is True
    assert "FLIGHT: DRY RUN" in rf.summary(rf.apply_flight(json.loads(json.dumps(b)), again))


def _record(**kw):
    """The bundle a launch leaves behind, as far as plan() reads it"""
    pl = rf.plan(run="runs/planned/ml_gsc_course_tilt00_lap60.yaml", launch="drone", **kw)
    return pl, json.loads(json.dumps(dict(rf.sections_for_bundle(pl), argv=pl["argv"], seq={"dry_run": True, "bench": False})))


def _other(arg):
    """a value of the launch argument that no layer sets"""
    node, p = rf.LAUNCH_TO_NODE[arg][0]
    v = rf.NODE_PARAMS[node][p]
    if isinstance(v, bool):
        return str(not v).lower()
    if isinstance(v, (int, float)):
        return str(v + 1)
    return dict(sink="bag", gsc_policy="owner", gsc_cam="cam.json", net_engine="models/learned/other.engine",
                gsc_onnx="models/learned/other.onnx", gsc_engine="models/learned/other.engine").get(arg, "2,2")


@pytest.mark.parametrize("arg", sorted(rf.LAUNCH_TO_NODE))
def test_an_argument_typed_on_a_relaunch_does_what_it_does_on_a_fresh_launch(arg):
    _, b = _record()
    typed = {arg: _other(arg)}
    fresh, _ = _record(typed=typed)
    again = rf.plan(bundle=b, launch="drone", typed=typed)
    assert again["node_params"] == fresh["node_params"] != b["node_params"]
    node, p = rf.LAUNCH_TO_NODE[arg][0]
    assert again["node_params_source"][node][p] == f"launch argument {arg} (command line)"


def test_an_engine_typed_alone_does_not_keep_the_default_onnx():
    """a record on the default pair (no layer names it), relaunched with gsc_engine:= alone: the launch arguments and the node agree"""
    pl = rf.plan(args="--profile course", launch="drone")
    assert pl["launch_args"]["gsc_onnx"] == (rf.GSC_DEFAULT_ONNX, rf.GSC_DEFAULT_SOURCE)
    b = json.loads(json.dumps(dict(rf.sections_for_bundle(pl), argv=pl["argv"], seq={"dry_run": True, "bench": False})))
    typed = {"gsc_engine": "models/learned/other.engine"}
    again, fresh = rf.plan(bundle=b, launch="drone", typed=typed), rf.plan(args="--profile course", launch="drone", typed=typed)
    for p in (again, fresh):
        g = p["node_params"]["gsc"]
        assert (g["gsc_onnx"], g["gsc_engine"]) == (p["launch_args"]["gsc_onnx"][0], p["launch_args"]["gsc_engine"][0]) == ("", typed["gsc_engine"])
    assert again["node_params"] == fresh["node_params"]


def test_a_relaunch_with_nothing_typed_is_the_record():
    pl, b = _record(typed={"frame_deadline_ms": "40"}, override=["gsc.gsc_max_hz=20"])
    again = rf.plan(bundle=b, launch="drone")
    assert again["node_params"] == pl["node_params"] and again["node_params_source"] == pl["node_params_source"]
    again = rf.plan(bundle=b, launch="drone", typed={"v3_cuda": "false"}, override=["gsc.gsc_max_hz=10"])     # both, over the record
    want = json.loads(json.dumps(pl["node_params"]))
    want["gate_detector"]["v3_cuda"], want["gsc"]["gsc_max_hz"] = False, 10.0
    assert again["node_params"] == want


def test_bench_replay_is_typed_every_launch(tmp_path):
    case = str(tmp_path / "case.json")
    with open(case, "w") as f:
        f.write("{}")
    _, b = _record(typed={"bench_replay": case})
    assert b["launch_args"]["bench_replay"] == case
    assert rf.plan(bundle=b, launch="drone")["launch_args"]["bench_replay"][0] == ""
    assert rf.plan(bundle=b, launch="drone", typed={"bench_replay": case})["launch_args"]["bench_replay"] == (case, "command line")
    from seqlib import launch_keys
    f = tmp_path / "bench.yaml"
    f.write_text(_read(os.path.join(REPO, "runs", "planned", "ml_gsc_course.yaml")).replace("launch:\n", "launch:\n  bench_replay: case.json\n", 1))
    with pytest.raises(launch_keys.LaunchKeyError, match="typed each time"):
        rf.plan(run=str(f), launch="drone")


def test_a_setting_two_nodes_share_is_one_value():
    _, b = _record()
    for kw in (dict(run="runs/planned/ml_gsc_course_tilt00_lap60.yaml"), dict(bundle=b)):
        for p, v in (("frame_deadline_ms", "40"), ("cuda_graph", "false"), ("gsc_green_sms", "2")):
            with pytest.raises(rf.RunFileError, match=p + " differs between nodes"):
                rf.plan(launch="drone", override=[f"gsc.{p}={v}"], **kw)


def test_bundle_set_refuses_an_argument_no_launch_has(tmp_path):
    for bad, msg in (("nonsense_arg=7", "not a launch argument"), ("dry_run=true", "DRY RUN unless fly:=true"), ("probe", "ARG=VALUE")):
        r = subprocess.run([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--run", "runs/planned/ml_gsc.yaml",
                            "--print", "--set", bad], cwd=REPO, capture_output=True, text=True)
        assert r.returncode != 0 and msg in r.stderr, (bad, r.stderr[-400:])


def _launch_file(name):
    pytest.importorskip("launch")
    pytest.importorskip("ament_index_python")
    import importlib.util
    sys.path.insert(0, LAUNCH)
    spec = importlib.util.spec_from_file_location(name.replace(".", "_"), os.path.join(LAUNCH, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_an_unknown_launch_argument_is_refused():
    """ros2 launch itself ignores an argument a launch file does not declare: `dry_run:=true` on the drone launch did nothing, silently"""
    for name in ("drone.launch.py", "look.launch.py"):
        mod = _launch_file(name)
        import aigp_launch_common as common
        c = _ctx()
        common._GIVEN[id(c)] = {"run", "dry_run"}
        with pytest.raises(RuntimeError, match="unknown launch argument.*dry_run:="):
            common.refuse_unknown_arguments(c, mod._arguments())
        common._GIVEN[id(c)] = {"run", "probe", "detector_mode"}
        common.refuse_unknown_arguments(c, mod._arguments())          # declared ones pass
        common._GIVEN[id(c)] = {"run", "fly"}
        if name == "drone.launch.py":
            common.refuse_unknown_arguments(c, mod._arguments())
            assert '"fly", default_value="false"' in _read(os.path.join(LAUNCH, name))
        else:
            with pytest.raises(RuntimeError, match="fly:="):
                common.refuse_unknown_arguments(c, mod._arguments())   # the look cannot arm: it has no fly


# ----------------------------------------------------------------------------------------------------- the bundle (needs the native modules)
def _bundle(args, tmp_path, name="b.json", cwd=REPO):
    out = str(tmp_path / name)
    r = subprocess.run([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--out", out] + args, cwd=cwd,
                       capture_output=True, text=True)
    if r.returncode != 0 and ("not built" in r.stderr or "ImportError" in r.stderr or "ModuleNotFoundError" in r.stderr):
        pytest.skip("the native modules / numpy are not built here: " + r.stderr.strip().splitlines()[-1])
    assert r.returncode == 0, r.stdout + r.stderr
    return out, r


def test_bundle_records_the_run_file_and_resolved_run_round_trips(tmp_path):
    out, _ = _bundle(["--run", "runs/planned/ml_gsc.yaml"], tmp_path)
    b = json.load(open(out))
    run = b["run"]
    assert run["file"]["content"] == _read(os.path.join(REPO, "runs", "planned", "ml_gsc.yaml"))
    assert any(lay["label"].startswith("runs/course_0185.yaml") for lay in run["layers"])      # the profile's content too
    assert set(b["launch_args"]) == set(rf.LAUNCH_DEFAULTS) and set(b["node_params"]) == set(rf.NODE_PARAMS) and b["ros"]["domain_id"] == 0
    # resolved_run.json -> the same bundle, key for key (and byte for byte)
    rr = rf.resolved_run(b, {"example": 1})
    p = tmp_path / "resolved_run.json"
    p.write_text(json.dumps(rr, indent=1))
    again = rf.load_resolved(str(p))
    assert again == b and json.dumps(again, indent=1) == json.dumps(b, indent=1)
    pl = rf.plan(bundle=again, launch="drone")                                           # launching from it: the same resolution
    assert {k: v[0] for k, v in pl["launch_args"].items()} == b["launch_args"] and pl["node_params"] == b["node_params"]
    assert pl["overrides"] == [] and pl["argv"] == b["argv"]
    # a hand-edited record is refused
    rr["bundle"]["launch_args"]["probe"] = "false"
    p.write_text(json.dumps(rr))
    with pytest.raises(rf.RunFileError, match="bundle_sha256"):
        rf.load_resolved(str(p))
    # making the bundle again from the run file gives the same bundle (the record is deterministic)
    out2, _ = _bundle(["--run", "runs/planned/ml_gsc.yaml"], tmp_path, "b2.json")
    assert open(out).read() == open(out2).read()


def test_bundle_of_a_drone_run_is_dry_unless_fly(tmp_path):
    out, r = _bundle(["--run", "runs/planned/ml_gsc_course.yaml", "--print"], tmp_path)
    b = json.load(open(out))
    assert b["seq"]["dry_run"] is True and b["flight"]["dry_run"] is True and "FLIGHT: DRY RUN" in r.stdout
    out, r = _bundle(["--run", "runs/planned/ml_gsc_course.yaml", "--print", "--set", "fly=true"], tmp_path, "fly.json")
    b = json.load(open(out))
    assert b["seq"]["dry_run"] is False and b["flight"]["fly"] is True and "FLIGHT: FLY, PROPS ON" in r.stdout


def test_bundle_print_shows_the_resolution_without_launching(tmp_path):
    _, r = _bundle(["--run", "runs/planned/ml_gsc.yaml", "--print", "--override", "gsc.gsc_threads=2", "--set", "probe=false"], tmp_path)
    assert "launch arguments (value  <- source):" in r.stdout and "gsc.gsc_threads" in r.stdout
    assert "overrides:" in r.stdout and "node_params.gsc.gsc_threads = 2" in r.stdout and "launch.probe = false" in r.stdout
    assert "ros: domain_id 0" in r.stdout


# ---------------------------------------------------------------------------------------------------------- a node with a parameter missing
def _node_binary(name):
    for base in (os.path.join(REPO, "ros2_ws", "install"), os.path.expanduser("~/rf_ws/install")):
        p = os.path.join(base, "aigp_nodes", "lib", "aigp_nodes", name)
        if os.path.exists(p):
            return p
    return None


@pytest.mark.parametrize("node,exe,section,param", [("estimator", "estimator_node", "estimator", "state_source"),
                                                   ("gsc", "gsc_node", "gsc", "gsc_threads")])
def test_a_node_with_a_parameter_missing_from_the_bundle_refuses_to_start(tmp_path, node, exe, section, param):
    binary = _node_binary(exe)
    if binary is None:
        pytest.skip(f"{exe} is not built here")
    out, _ = _bundle(["--run", "runs/planned/ml_gsc.yaml"], tmp_path)
    b = json.load(open(out))
    del b["node_params"][section][param]
    b["ros"]["fastdds_profile"] = "none"                 # run from a directory with no Fast DDS profile (the launch starts nodes in config/fastdds_shm)
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(b))
    r = subprocess.run([binary, "--aigp-bundle", str(broken), "--ros-args", "-p", f"bundle:={broken}"], capture_output=True, text=True, timeout=60, cwd=str(tmp_path))
    text = r.stdout + r.stderr
    assert r.returncode != 0
    assert f"no node_params.{section}.{param}" in text and "refusing to start" in text, text[-600:]


def test_a_flight_with_no_gate_source_still_records_its_camera(tmp_path):
    """the bundle has the camera and no detector, which is how drone.launch.py picks image_source_node; --camera off has neither"""
    # --gate-map has no off switch, only its yaml key
    (tmp_path / "hover.yaml").write_text(json.dumps(dict(law="hover", gate_source="none", gate_map=False)))
    hover = ["--", "--drone", "gollum", "--config", "", "--run-config", str(tmp_path / "hover.yaml"), "--runs-dir", str(tmp_path)]
    v = json.load(open(_bundle(hover, tmp_path)[0]))["vision"]
    assert v["camera"]["fps"] > 0 and "detector" not in v and "map_mode" not in v
    assert "vision" not in json.load(open(_bundle(hover + ["--camera", "off"], tmp_path)[0]))


def test_a_node_of_a_local_run_started_outside_the_profile_directory_refuses(tmp_path):
    """aigp::init: a process of a localhost-only run that is not in config/fastdds_local would open the graph to the network"""
    binary = _node_binary("estimator_node")
    if binary is None:
        pytest.skip("estimator_node is not built here")
    out, _ = _bundle(["--run", "runs/planned/ml_gsc.yaml"], tmp_path)
    assert json.load(open(out))["ros"]["fastdds_profile"] == "local"
    r = subprocess.run([binary, "--aigp-bundle", out, "--ros-args", "-p", f"bundle:={out}"], capture_output=True, text=True, timeout=60,
                       cwd=str(tmp_path))
    assert r.returncode != 0 and "localhost-only" in r.stdout + r.stderr, (r.stdout + r.stderr)[-600:]


def _launch_common():
    pytest.importorskip("launch")
    sys.path.insert(0, os.path.join(REPO, "ros2_ws", "src", "aigp_nodes", "launch"))
    import aigp_launch_common as common
    return common


def _ctx(**cfg):
    from launch import LaunchContext
    c = LaunchContext()
    c.launch_configurations.update(cfg)
    return c


def test_replay_run_directory_is_not_a_run_file(tmp_path):
    """replay.launch.py's run:= is the recording's directory: never read as a run file, so its args:= is used, not refused"""
    common = _launch_common()
    rec = tmp_path / "0200_auto"
    rec.mkdir()
    assert common._run_file(_ctx(run=str(rec), args="--drone gollum")) is None
    assert common._given_bundle(_ctx(run=str(rec))) == (None, None)


def test_a_run_file_with_args_is_still_refused(tmp_path):
    common = _launch_common()
    f = tmp_path / "x.yaml"
    f.write_text("drone: gollum\n")
    with pytest.raises(RuntimeError, match="args:= cannot be combined"):
        common.make_plan(_ctx(run=str(f), args="--drone gollum"))


def _in_mode(tmp_path, mode):
    """a run file that flies another detector (none is committed: every planned file is ml_gsc): ml_gsc_course.yaml, its mode and detector"""
    det = dict(rf.DETECTOR_MODES[mode]["opts"]).get("--gate-detector", "learned")
    text = _read(os.path.join(REPO, "runs", "planned", "ml_gsc_course.yaml"))
    for old, new in (("  detector_mode: ml_gsc ", f"  detector_mode: {mode} "), ("gate_detector: learned\n", f"gate_detector: {det}\n")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    f = tmp_path / f"{mode}.yaml"
    f.write_text(text)
    return str(f)


def test_the_detector_mode_options_are_recorded_with_what_they_replaced(tmp_path):
    for mode, det in (("v3_gsc", "V3"), ("ml_gsc", "learned"), ("ml", "learned"), ("v1pv2_gsc", "V1pV2")):
        pl = rf.plan(run=_in_mode(tmp_path, mode), launch="drone")
        d = pl["detector_mode_options"]
        assert d["mode"] == mode and rf.sections_for_bundle(pl)["detector_mode_options"] == d
        by = {o["key"]: o for o in d["options"]}
        assert by["gate_detector"]["value"] == det and by["gate_map_preset"]["value"] == "gpn" and all(o["injected"] for o in d["options"])
        # 2026-12-06: the GSC modes no longer turn the view correlation off (it covers partial rows now): the run file says it
        assert "gate_map_view_corr" not in by
        assert (d["run_config"] is not None) == (mode in ("ml_gsc", "ml"))
    rc = rf.plan(run="runs/planned/ml_gsc_course.yaml", launch="drone")["detector_mode_options"]["run_config"]
    lat = {p["key"]: p for p in rc["params"]}["DET_NET_LAT_P99_MS"]
    assert lat["value"] == 10000.0 and lat["replaces"] != lat["value"]


@pytest.mark.parametrize("path", PLANNED, ids=os.path.basename)
def test_every_planned_file_flies_the_main_net_and_gsc(path):
    """ML + GSC is the default of every trajectory, the committed ones and the ones to come (Alexander, 2026-12-10): a run file says so
    itself. Another detector is typed (detector_mode:=ml) or flown from a run file that is not in runs/planned/"""
    import yaml
    cfg = yaml.safe_load(_read(path))
    assert cfg["launch"]["detector_mode"] == "ml_gsc"
    for opt, want in rf.DETECTOR_MODES["ml_gsc"]["opts"]:
        if opt != "--run-config":
            key, val = rf._opt_key(opt, want)
            assert cfg.get(key, val) == val, key             # a file that leaves it out gets it from the mode


def test_the_profiles_say_the_main_net_too():
    import yaml
    assert rf.LAUNCH_DEFAULTS["detector_mode"] == "ml_gsc"
    for name in ("course", "gazebo_se3"):
        cfg = yaml.safe_load(_read(os.path.join(REPO, "runs", name + ".yaml")))
        assert (cfg["gate_detector"], cfg["gate_map_preset"]) == ("learned", "gpn"), name


def test_ml_runs_the_main_net_exactly_as_ml_gsc():
    """ml's start_sequence options are ml_gsc's (the run config, the detector, the preset): the same main net, the same fusion of its rows,
    so detector_mode:=ml can be typed on any planned file"""
    run = "runs/planned/ml_gsc_course_tilt00_lap60.yaml"
    a, b = rf.plan(run=run, launch="drone"), rf.plan(run=run, launch="drone", typed={"detector_mode": "ml"})
    assert a["argv"] == b["argv"] and b["launch_args"]["detector_mode"] == ("ml", "command line")
    assert rf.DETECTOR_MODES["ml"]["opts"] == rf.DETECTOR_MODES["ml_gsc"]["opts"] and not rf.DETECTOR_MODES["ml"]["gsc"]
    assert b["node_params"]["gate_detector"] == a["node_params"]["gate_detector"]
    assert rf.DETECTOR_MODES["v1pv2_gsc"] == dict(rf.DETECTOR_MODES["v3_gsc"], opts=(("--gate-detector", "V1pV2"), ("--gate-map-preset", "gpn")))


def test_a_run_file_that_contradicts_its_detector_mode_is_refused(tmp_path):
    src = _read(os.path.join(REPO, "runs", "planned", "ml_gsc_course.yaml"))
    assert src.count("gate_map_preset: gpn\n") == 1
    f = tmp_path / "bad.yaml"
    f.write_text(src.replace("gate_map_preset: gpn\n", "gate_map_preset: none\n"))
    with pytest.raises(rf.RunFileError, match="gate_map_preset"):
        rf.plan(run=str(f), launch="drone")


def test_only_a_simulator_bundle_carries_the_sim_plant(tmp_path):
    """S4/2.10: tools/ros2/plant/<drone>.yaml is the SIMULATOR's quadcopter, and _plant() builds it from ~20 sim-only FC
    dump settings (tpa_mode, dyn_idle_*, thrust_linear, feature AIRMODE, ...). A real flight must not depend on them:
    a drone launch's bundle says why it has no plant, a gazebo one has the plant file."""
    out, _ = _bundle(["--run", "runs/planned/ml_gsc_course_tilt00_lap60.yaml", "--launch", "drone"], tmp_path, "d.json")
    b = json.load(open(out))
    assert b["sim"]["plant"] is None and "drone" in b["sim"]["plant_note"]
    out, _ = _bundle(["--run", "runs/planned/ml_gsc_course_tilt00_lap60.yaml", "--launch", "gazebo"], tmp_path, "g.json")
    b = json.load(open(out))
    assert b["sim"]["plant"]["file"] == os.path.join("tools", "ros2", "plant", "gollum.yaml")


def test_a_bundle_made_in_another_directory_is_the_same_bundle(tmp_path):
    """the se3 table too: course.check_table hashes the REPOSITORY's file, so a file of the same relative name where the command was
    typed must not be the one flown"""
    run = os.path.join(REPO, "runs", "planned", "ml_gsc_course_tilt00_lap60.yaml")
    here, _ = _bundle(["--run", run], tmp_path, "here.json")
    decoy = tmp_path / "courses" / "pq1" / "traj_loop21_yaw_tilt00_lap60.csv"
    decoy.parent.mkdir(parents=True)
    decoy.write_text("not the table")
    there, _ = _bundle(["--run", run], tmp_path, "there.json", cwd=str(tmp_path))
    here, there = json.load(open(here)), json.load(open(there))
    assert there["guidance"]["course"]["se3"]["table"] == os.path.join(REPO, "courses", "pq1", decoy.name)
    assert there == here


def test_a_bundle_for_a_typed_drone_is_that_drones(tmp_path):
    run = ["--run", "runs/" + DAY_ONE + ".yaml"]
    out, _ = _bundle(run + ["--set", "drone=gimli"], tmp_path, "gimli.json")
    b = json.load(open(out))
    assert b["drone"] == "gimli" and b["seq"]["dry_run"] is True
    assert GIMLI_DUMP in json.dumps(b["launch_settings"]) and "2026-09-22_1_acclpf10" not in json.dumps(b["launch_settings"])
    assert rf.plan(bundle=b)["argv"] == b["argv"] == rf.plan(bundle=b, typed={"drone": "gimli"})["argv"]
    with pytest.raises(rf.RunFileError, match="made for gimli"):                             # a record is resolved for ONE drone
        rf.plan(bundle=b, typed={"drone": "gollum"})
    r = subprocess.run([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--out", str(tmp_path / "typo.json"), *run,
                        "--set", "drone=gimly"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "gimly" in r.stdout + r.stderr, r.stdout + r.stderr
