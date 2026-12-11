"""tools/scenario.py: every scenario file loads, a misspelt key stops it, the pass marks judge as written, and the
kinds that run anywhere dry-run to the commands they would run.

    python -m pytest -q tools/test_scenario.py
"""
import contextlib
import io
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scenario as sc  # noqa: E402

FILES = sc.scenario_files()


def write(text):
    fd, p = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    return p


@pytest.mark.parametrize("name", FILES, ids=os.path.basename)
def test_every_scenario_file_loads(name):
    s = sc.load(name)
    assert s["kind"] in sc.KINDS and s["repeat"] >= 1 and isinstance(s["expect"], dict)


def test_there_is_a_scenario_of_each_kind():
    kinds = {sc.load(f)["kind"] for f in FILES}
    assert kinds == set(sc.KINDS), kinds


@pytest.mark.parametrize("text,word", [
    ("kind: slam\nslam: {source: synthetic}\nrepaet: 3\n", "repaet"),                         # a top-level typo
    ("kind: slam\nslam: {source: synthetic, refrence: none}\n", "refrence"),                  # a typo in a block
    ("kind: sim\nsim: {world: gazebo, fc: betaflight}\n", "sitl_config"),                     # betaflight without its config
    ("kind: sim\nsim: {world: none, fc: betaflight, sitl_config: x, rtf: 0.5}\n", "rtf"),     # the real-time SITL paced
    ("kind: sim\nsim: {world: none, fc: model, lockstep: true}\n", "lockstep"),               # lockstep without Gazebo
    ("kind: fake\nargs: --law hover\n", "args"),                                              # args not a list
    ("kind: slam\nslam: {source: walk}\n", "path"),                                           # a walk with no path
    ("kind: flying\n", "kind"),
    ("kind: slam\nslam: {source: synthetic}\nexpect: {maximum: {x: 1}}\n", "maximum"),
])
def test_a_wrong_key_stops_the_run(text, word):
    p = write(text)
    try:
        with pytest.raises(SystemExit) as e:
            sc.load(p)
        assert word in str(e.value), str(e.value)
    finally:
        os.remove(p)


def test_judge():
    ok = {"exit_code": 0, "phases": ["PREFLIGHT", "TAKEOFF", "HOVER", "COURSE", "LAND"], "land_reason": "stop reached at s 289",
          "checks": {"seq_check": 0, "link": 1}, "plan_rms_m": 0.02, "landmarks": 11}
    assert sc.judge({"exit_code": 0, "phases": ["TAKEOFF", "COURSE", "LAND"], "land_reason": "stop reached",
                     "checks": ["seq_check"], "max": {"plan_rms_m": 0.05}, "min": {"landmarks": 11}}, ok) == []
    why = sc.judge({"phases": ["COURSE", "TAKEOFF"]}, ok)                       # out of order
    assert len(why) == 1 and "in that order" in why[0]
    assert sc.judge({"checks": ["link"]}, ok) == ["link FAIL"]
    assert sc.judge({"checks": ["gates"]}, ok) == ["gates did not run"]
    assert sc.judge({"max": {"plan_rms_m": 0.01}}, ok) and sc.judge({"min": {"landmarks": 12}}, ok)
    assert sc.judge({"max": {"missing_metric": 1}}, ok)                         # a metric the run did not give fails
    assert sc.judge({"exit_code": 0}, {"exit_code": None})                      # a timeout fails


def test_wsl_path():
    if os.name != "nt":
        pytest.skip("Windows paths")
    assert sc.wsl_path("C:\\Users\\me\\x.yaml") == "/mnt/c/Users/me/x.yaml"
    assert sc.wsl_path("d:/data/run") == "/mnt/d/data/run"


@pytest.mark.parametrize("name", [f for f in FILES if sc.platform_of(sc.load(f)) == "here"], ids=os.path.basename)
def test_dry_run_of_what_runs_anywhere(name):
    out = tempfile.mkdtemp()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = sc.main([name, "--dry-run", "--out", out])
    assert rc == 0, buf.getvalue()
    assert "[" in buf.getvalue(), "a dry run prints each command"
    assert not os.listdir(out), "a dry run writes nothing"
