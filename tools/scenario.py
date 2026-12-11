#!/usr/bin/env python3
"""Run a scenario: ONE yaml file that says what to run and what counts as a pass.

    python tools/scenario.py scenarios/slam_demo.yaml
    python tools/scenario.py sim/scenarios/course_gazebo_tilt00_lap60.yaml --repeat 10     # a reliability batch
    python tools/scenario.py sim/scenarios/hover_sim_rate.yaml --dry-run                   # the commands only, nothing runs
    python tools/scenario.py --list                                # the scenarios in scenarios/ and sim/scenarios/

What it can run (the file's `kind:`):
  slam    the gate map from a walk, a flight's csv, a regression baseline or a synthetic walk, everything logged
          (tools/slam/slam_run.py, which runs tools/slam/gate_slam.py's solve)
  fake    start_sequence.py against the fake FC and toy plant, on this machine (onboard/seqlib/fakes.py)
  sim     the ROS 2 graph on the simulated drone: Betaflight's SITL (or sim_node's model FC), with or without Gazebo
  replay  the regression replay against regression/baseline (tools/replay/run.py check)
  tests   test files or folders: pytest where a file has test functions, else the file run as a script
  setup   build what `sim` needs: Betaflight's SITL builds, their configurations, the ROS workspace, the native modules

The same file runs on any machine. What differs between machines (where ROS, Betaflight and the results live) is a
key of local.yaml, never of the scenario, and no environment variable is read or set. On Windows a `sim` or `setup`
scenario (and any with `platform: linux`) is run in WSL by this same script. Every key is checked: a misspelt one
stops the run before anything starts. What each kind takes: docs/runbooks/scenarios.md.

Results go to RESULTS/<name>/<YYYYmmdd_HHMMSS>/: attempt_NN/ (the commands' logs, the run, its scores, attempt.json)
and summary.json beside them. RESULTS is --out, else local.yaml's `results:`, else ~/aigp_results. The exit code is 0
when the share of passing attempts reaches `expect.pass_rate` (default: all of them).
"""
import argparse
import datetime
import json
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
import localcfg  # noqa: E402

try:
    import yaml
except ImportError:
    sys.exit("scenario.py needs PyYAML in this Python (pip install pyyaml, or the aigp env)")

SCENARIOS = os.path.join(REPO, "scenarios")
SIM_SCENARIOS = os.path.join(REPO, "sim", "scenarios")     # the scenarios that need a simulator
SIM_TOOLS = os.path.join(REPO, "sim", "tools")             # what a sim attempt starts beside the launch, and its scorers
TEST_PATHS = [os.path.join(REPO, p) for p in ("flight_client", "onboard", os.path.join("onboard", "msp"))]

# local.yaml keys this script reads (`<key>_windows` first on Windows), and what each is without the key
MACHINE = {
    "results": "~/aigp_results",                       # where results go (on WSL keep it on the Linux disk)
    "wsl_distro": "",                                  # Windows: the WSL distribution for linux scenarios ('' = WSL's default)
    "ros_setup": "/opt/ros/humble/setup.bash",         # ROS 2's own setup script
    "ros_ws": "~/aigp_ros2",                           # the built workspace: ros2_ws/build.sh --base DIR
    "betaflight_lockstep": "~/betaflight-4.4.3-lockstep",   # build_sitl.sh --lockstep --dir DIR
    "betaflight": "~/betaflight-4.4.3",                # build_sitl.sh --dir DIR (the real-time SITL)
    "sitl_configs": "~/bf_sitl",                       # sitl_setup.py --work DIR/<name>
    "flightlogs": "",                                  # the recorded runs (replay cases that read one)
}

COMMON = {"name", "kind", "description", "repeat", "timeout_s", "expect", "platform"}
KINDS = {
    "slam": {"slam"},
    "fake": {"drone", "profile", "args", "params"},
    "sim": {"drone", "profile", "args", "params", "sim", "score"},
    "replay": {"replay"},
    "tests": {"tests"},
    "setup": {"setup"},
}
SLAM_KEYS = {"source", "path", "camera", "reference", "fc_attitude", "gate_heights", "oracle", "show_map",
             "pattern", "max_off_axis", "truth", "steps", "plots", "track", "occlusion",
             "prior_map", "prior_seed", "prior_sigma", "prior_yaw_sigma", "rigid_stacks"}
SIM_KEYS = {"world", "fc", "lockstep", "sitl_config", "rtf", "stage", "look", "plant_file", "launch", "record_truth", "world_map"}
REPLAY_KEYS = {"cases", "keep"}
SETUP_KEYS = {"betaflight", "sitl_configs", "ros_ws", "native", "ros_workers", "cmake_args", "native_args"}
SITL_CONFIG_KEYS = {"name", "drone", "build", "rate", "dshot"}
EXPECT_KEYS = {"exit_code", "phases", "land_reason", "checks", "max", "min", "pass_rate"}
# the scorers tools/scenario.py can run on a sim attempt (sim/tools/*.py, each with --root): name -> argument form
SCORERS = {
    "gates": "truth", "track": "run", "freeze": "run", "seq_check": "run", "link": "run",
    "fixes": "run", "esterr": "run", "clocks": "run", "timing": "run",
}
PHASE_RE = re.compile(r"\s*([\d.]+)\s+phase\s+(\w+)\s*(.*)")
WIN_DELAY_LOAD = (0xC06D007F, -1073741697)             # a DLL not found at delay-load: an unactivated conda env


class ScenarioError(SystemExit):
    pass


def die(msg):
    raise ScenarioError("scenario: " + msg)


# ------------------------------------------------------------------ the file
def load(path):
    try:
        with open(path, encoding="utf-8") as fh:
            sc = yaml.safe_load(fh)
    except OSError as e:
        die(f"cannot read {path}: {e}")
    if not isinstance(sc, dict):
        die(f"{path}: a scenario is a mapping (kind:, name:, ...)")
    kind = sc.get("kind")
    if kind not in KINDS:
        die(f"{path}: kind: {kind!r} -- one of {', '.join(KINDS)}")
    unknown = set(sc) - COMMON - KINDS[kind]
    if unknown:
        die(f"{path}: {', '.join(sorted(unknown))} is not a key of a {kind} scenario (keys: "
            f"{', '.join(sorted(COMMON | KINDS[kind]))})")
    sc.setdefault("name", os.path.splitext(os.path.basename(path))[0])
    sc.setdefault("repeat", 1)
    sc.setdefault("expect", {"exit_code": 0})

    def keys(block, allowed, what):
        if block is None:
            return
        if not isinstance(block, dict):
            die(f"{path}: {what}: a mapping")
        bad = set(block) - allowed
        if bad:
            die(f"{path}: {what}: {', '.join(sorted(bad))} unknown (keys: {', '.join(sorted(allowed))})")

    keys(sc["expect"], EXPECT_KEYS, "expect")
    keys(sc.get("slam"), SLAM_KEYS, "slam")
    keys(sc.get("sim"), SIM_KEYS, "sim")
    keys(sc.get("replay"), REPLAY_KEYS, "replay")
    keys(sc.get("setup"), SETUP_KEYS, "setup")
    for c in (sc.get("setup") or {}).get("sitl_configs") or []:
        keys(c, SITL_CONFIG_KEYS, "setup.sitl_configs[]")
    if kind == "slam":
        src = (sc.get("slam") or {}).get("source")
        if src not in ("synthetic", "walk", "flight", "baseline"):
            die(f"{path}: slam.source: {src!r} -- synthetic | walk | flight | baseline")
        if src != "synthetic" and not sc["slam"].get("path"):
            die(f"{path}: slam.path: the {src} to map")
        if src != "synthetic" and (sc["slam"].get("track") or sc["slam"].get("occlusion")):
            die(f"{path}: slam.track and slam.occlusion are for a synthetic walk")
    if kind == "sim":
        s = sc.setdefault("sim", {})
        s.setdefault("world", "gazebo")
        s.setdefault("fc", "betaflight")
        s.setdefault("lockstep", s["world"] == "gazebo" and s["fc"] == "betaflight")
        if s["world"] not in ("gazebo", "none"):
            die(f"{path}: sim.world: gazebo | none")
        if s["fc"] not in ("betaflight", "model"):
            die(f"{path}: sim.fc: betaflight | model")
        if s["lockstep"] and (s["world"] != "gazebo" or s["fc"] != "betaflight"):
            die(f"{path}: sim.lockstep is Betaflight's lockstep SITL under Gazebo (world: gazebo, fc: betaflight)")
        if s["fc"] == "betaflight" and not s.get("sitl_config"):
            die(f"{path}: sim.sitl_config: the configured SITL directory's name under local.yaml's sitl_configs "
                f"(a setup scenario makes them: scenarios/setup_sim.yaml)")
        if s["fc"] == "betaflight" and not s["lockstep"] and float(s.get("rtf", 1.0)) != 1.0:
            die(f"{path}: sim.rtf {s['rtf']}: the real-time SITL keeps wall time (gazebo.launch.py refuses a paced clock "
                f"with it); lockstep: true to pace")
        for k in sc.get("score") or []:
            if k not in SCORERS:
                die(f"{path}: score: {k} -- one of {', '.join(SCORERS)}")
    if kind == "tests" and not isinstance(sc.get("tests"), list):
        die(f"{path}: tests: a list of test files or folders")
    if kind in ("fake", "sim"):
        for k in ("args",):
            if k in sc and not isinstance(sc[k], list):
                die(f"{path}: {k}: a list (one option or value an item)")
        if "params" in sc and not isinstance(sc["params"], dict):
            die(f"{path}: params: a mapping of flight_client/params.yaml keys")
    try:
        sc["repeat"] = int(sc["repeat"])
    except (TypeError, ValueError):
        die(f"{path}: repeat: a whole number")
    return sc


def machine():
    out = {}
    for k, d in MACHINE.items():
        v = localcfg.get(k, d)
        out[k] = os.path.expanduser(v) if v and (v.startswith("~") or k != "wsl_distro") else v
    return out


def platform_of(sc):
    return sc.get("platform") or ("linux" if sc["kind"] in ("sim", "setup") else "here")


# ------------------------------------------------------------------ Windows -> WSL
def wsl_path(p):
    p = os.path.abspath(p)
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if not m:
        die(f"{p}: not a drive path WSL can reach")
    return "/mnt/" + m.group(1).lower() + "/" + m.group(2).replace("\\", "/")


def run_in_wsl(argv, a, mach):
    """This script again, inside WSL, with the same arguments (paths made WSL's)."""
    wsl = shutil.which("wsl.exe") or shutil.which("wsl")
    if not wsl:
        die("this scenario runs on Linux and there is no WSL here (wsl.exe)")
    args = [wsl_path(a.scenario)]
    if a.repeat is not None:
        args += ["--repeat", str(a.repeat)]
    if a.out:
        args += ["--out", a.out if a.out.startswith("/") or a.out.startswith("~") else wsl_path(a.out)]
    if a.dry_run:
        args.append("--dry-run")
    cmd = [wsl] + (["-d", mach["wsl_distro"]] if mach["wsl_distro"] else []) + ["--", "python3", wsl_path(__file__)] + args
    print("scenario: a linux scenario, run in WSL:\n  " + " ".join(shlex.quote(x) for x in cmd), flush=True)
    return subprocess.call(cmd)


# ------------------------------------------------------------------ running things
def q(argv):
    return " ".join(shlex.quote(str(x)) for x in argv)


class Attempt:
    def __init__(self, root, dry):
        self.root, self.dry, self.steps = root, dry, []
        if not dry:
            os.makedirs(root, exist_ok=True)

    def run(self, name, argv, timeout=None, cwd=REPO, check=False):
        """One command, its output to <name>.log; its exit code (None when it timed out)."""
        log = os.path.join(self.root, name + ".log")
        self.steps.append({"step": name, "argv": [str(x) for x in argv], "log": log})
        print(f"  [{name}] {q(argv)}", flush=True)
        if self.dry:
            return 0
        t0 = time.time()
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            p = subprocess.Popen([str(x) for x in argv], cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL, start_new_session=(os.name != "nt"))
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop_group(p)
                rc = None
            except KeyboardInterrupt:
                stop_group(p)
                raise
        self.steps[-1].update(rc=rc, seconds=round(time.time() - t0, 1))
        if rc in WIN_DELAY_LOAD:
            print(f"  [{name}] exit 0x{rc & 0xFFFFFFFF:X}: a DLL was not found at load. This Python is a conda env run "
                  f"without activation: `conda activate <env>` first", flush=True)
        if check and rc != 0:
            die(f"{name} failed (exit {rc}): {log}")
        return rc

    def tail(self, name, n=3):
        try:
            with open(os.path.join(self.root, name + ".log"), encoding="utf-8", errors="replace") as fh:
                return [x.rstrip() for x in fh.readlines()[-n:]]
        except OSError:
            return []


def stop_group(p):
    """SIGINT to the command's process group (a launch tears its nodes down on it), then SIGKILL."""
    if os.name == "nt":
        p.kill()
        p.wait()
        return
    for sig, wait in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def py_with_paths(paths, code_or_file, args, script=True):
    """`python -c` that puts `paths` first on sys.path and then runs a file as __main__ (or pytest): the paths without
    PYTHONPATH."""
    if script:
        code = ("import sys, runpy; sys.path[:0] = %r; sys.argv = [%r] + %r; runpy.run_path(%r, run_name='__main__')"
                % (paths, code_or_file, list(args), code_or_file))
    else:
        code = "import sys; sys.path[:0] = %r; import pytest; sys.exit(pytest.main(%r))" % (paths, list(args))
    return [sys.executable, "-c", code]


def ros(mach, argv):
    """argv under ROS 2: its setup script and the workspace's, sourced in the child's own shell (ROS's environment is
    made by its scripts; this script sets none)."""
    ws = os.path.join(mach["ros_ws"], "install", "setup.bash")
    for f in (mach["ros_setup"], ws):
        if not os.path.isfile(f):
            die(f"no {f} on {platform.node()}: local.yaml's ros_setup / ros_ws (scenarios/setup_sim.yaml builds the "
                f"workspace); from Windows, local.yaml's wsl_distro names the WSL distribution that has ROS")
    return ["bash", "-c", f"source {shlex.quote(mach['ros_setup'])} && source {shlex.quote(ws)} && exec {q(argv)}"]


def run_config(att, sc):
    """The scenario's params: as a run config (--run-config FILE with a params: block); None without any."""
    if not sc.get("params"):
        return None
    f = os.path.join(att.root, "run_config.yaml")
    if not att.dry:
        with open(f, "w", encoding="utf-8") as fh:
            fh.write("# written by tools/scenario.py from the scenario's params:\n")
            yaml.safe_dump({"params": sc["params"]}, fh, sort_keys=False)
    return f


def stack_args(sc, att, runs, extra=()):
    a = ["--drone", sc.get("drone", "gollum"), "--fake", "--runs-dir", runs]
    if sc.get("profile"):
        a += ["--profile", sc["profile"]]
    a += list(extra)
    rc = run_config(att, sc)
    if rc:
        a += ["--run-config", rc]
    return a + [str(x) for x in sc.get("args") or []]


def run_made(runs, log=None):
    """The run this attempt's command made, not "the newest by mtime": `runs` is this attempt's own directory, so its run folders
    are this attempt's. One folder: it. Several (a service run, a restarted logger): the one the command's log (`log`: its file)
    names by path or folder name; none or more than one named, or none named and several there, is an error listing them."""
    try:
        ds = sorted(os.path.join(runs, d) for d in os.listdir(runs)
                    if os.path.isfile(os.path.join(runs, d, "events.txt")) or os.path.isfile(os.path.join(runs, d, "meta.json")))
    except OSError:
        return None
    if len(ds) <= 1:
        return ds[0] if ds else None
    text = ""
    if log:
        try:
            with open(log, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            pass
    named = [d for d in ds if os.path.basename(d) in text]
    if len(named) == 1:
        return named[0]
    die(f"{len(ds)} runs under {runs} and the command's log names {len(named)} of them: {', '.join(os.path.basename(d) for d in ds)}")


def flight_metrics(run_dir, att, truth_csv=None):
    """What a flown run says of itself: its phases in order, LAND's reason, the course's time and cross-track, the
    hover's height error and drift (the drift from the simulator's truth when there is one)."""
    m = {}
    if not run_dir:
        m["run"] = None
        return m
    m["run"] = run_dir
    ev = os.path.join(run_dir, "events.txt")
    if os.path.isfile(ev):
        with open(ev, encoding="utf-8", errors="replace") as fh:
            ph = [(float(x.group(1)), x.group(2), x.group(3).strip()) for x in (PHASE_RE.match(ln) for ln in fh) if x]
        m["phases"] = [p[1] for p in ph]
        land = [p for p in ph if p[1] == "LAND"]
        m["land_reason"] = land[0][2] if land else None
        t = {}
        for p in ph:
            t.setdefault(p[1], p[0])
        if "COURSE" in t and "LAND" in t:
            m["course_s"] = round(t["LAND"] - t["COURSE"], 2)
        if "TAKEOFF" in t and "LAND" in t:
            m["airborne_s"] = round(t["LAND"] - t["TAKEOFF"], 2)
    if not os.path.isdir(os.path.join(run_dir, "csv")) and os.path.isfile(os.path.join(run_dir, "flight.aigplog")):
        att.run("export_csv", [sys.executable, os.path.join(REPO, "onboard", "export_aigplog.py"),
                               os.path.join(run_dir, "flight.aigplog")], timeout=600)
    import csv
    course = os.path.join(run_dir, "csv", "course.csv")
    if os.path.isfile(course):
        with open(course, encoding="utf-8", errors="replace") as fh:
            ct = [float(r["cross_track"]) for r in csv.DictReader(fh) if r.get("cross_track") not in (None, "", "nan")]
        if ct:
            m["cross_track_rms_m"] = round(math.sqrt(sum(c * c for c in ct) / len(ct)), 4)
            m["cross_track_max_m"] = round(max(abs(c) for c in ct), 4)
    cmd = os.path.join(run_dir, "csv", "cmd.csv")
    if os.path.isfile(cmd):
        with open(cmd, encoding="utf-8", errors="replace") as fh:
            hov = [r for r in csv.DictReader(fh) if r.get("phase") == "HOVER"]
        if hov:
            half = hov[len(hov) // 2:]                  # the settled half, as onboard/test_start_sequence.py judges it
            m["hover_alt_err_m"] = round(sum(float(r["z_up"]) - float(r["z_ref_up"]) for r in half) / len(half), 4)
            t_a, t_b = float(hov[0]["t_mono_s"]), float(hov[-1]["t_mono_s"])
            truth = [r for r in _truth_rows(truth_csv) if t_a <= r[0] <= t_b] if truth_csv else []
            if truth:                                   # the simulator's true position (one clock with the log: clocks.py)
                n0, e0 = truth[0][1], truth[0][2]
                m["hover_drift_m"] = round(max(math.hypot(n - n0, e - e0) for _, n, e in truth), 4)
                m["hover_drift_source"] = "truth"
            else:                                       # the estimate's own: a fake's says how far IT thinks it went
                n0, e0 = float(hov[0]["px"]), float(hov[0]["py"])
                m["hover_drift_m"] = round(max(math.hypot(float(r["px"]) - n0, float(r["py"]) - e0) for r in hov), 4)
                m["hover_drift_source"] = "estimate"
    return m


def _truth_rows(path):
    """rec_truth.py's true rows: (t, north, east)."""
    import csv
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return [(float(r["t"]), float(r["pn"]), float(r["pe"])) for r in csv.DictReader(fh) if r.get("src") == "truth"]
    except (OSError, KeyError, ValueError):
        return []


# ------------------------------------------------------------------ the kinds
def do_slam(sc, att, mach):
    """tools/slam/slam_run.py into the attempt's folder: the solve gate_slam.py runs, with everything it did logged beside
    map.json and score.json (its README.txt lists the files)."""
    s = sc["slam"]
    src = s["source"]

    def here(p):
        if p.startswith("{results}"):             # this machine's results root (local.yaml results:), not a home path in the yaml
            p = mach["results"] + p[len("{results}"):]
        return os.path.join(REPO, p) if not os.path.isabs(os.path.expanduser(p)) else os.path.expanduser(p)

    if src == "synthetic":
        spec = "synthetic:" + s.get("pattern", "gates") + (f"@{s['max_off_axis']}" if s.get("max_off_axis") is not None else "")
    else:
        spec = f"{src}:{here(s['path'])}"
    cmd = [sys.executable, os.path.join(REPO, "tools", "slam", "slam_run.py"), spec, "--out", att.root]
    if s.get("camera"):
        cmd += ["--camera", here(s["camera"])]
    if s.get("truth"):
        cmd += ["--truth", here(s["truth"])]
    if s.get("steps"):
        cmd += ["--steps", str(int(s["steps"]))]
    if s.get("gate_heights"):                     # a list of the course's stand heights, m above the floor
        h = s["gate_heights"]
        cmd += ["--gate-heights", ",".join(str(float(x)) for x in (h if isinstance(h, (list, tuple)) else [h]))]
    if s.get("prior_map"):                        # a course map as a prior on the gates (gate_slam.py --prior-map; off when absent)
        cmd += ["--prior-map", here(s["prior_map"])]
        if s.get("prior_seed"):
            cmd.append("--prior-seed")
        if s.get("prior_sigma") is not None:
            cmd += ["--prior-sigma", str(float(s["prior_sigma"]))]
        if s.get("prior_yaw_sigma") is not None:
            cmd += ["--prior-yaw-sigma", str(float(s["prior_yaw_sigma"]))]
    if s.get("track"):                            # a synthetic walk's course: a tools/slam/tracks.py name, random:SEED, pq1 or a file
        t = str(s["track"])
        cmd += ["--track", here(t) if t.endswith(".json") else t]
    for k, flag in (("fc_attitude", "--fc-attitude"), ("oracle", "--oracle"), ("occlusion", "--occlusion")):
        if s.get(k):
            cmd.append(flag)
    if s.get("rigid_stacks", True) is False:      # a stack is one frame unless the scenario says `rigid_stacks: false`
        cmd.append("--free-stacks")
    if not s.get("plots", True):
        cmd.append("--no-plots")
    if not s.get("show_map", True):
        cmd.append("--no-map-page")
    ref = s.get("reference", None if s.get("track") else "flight_client/course_map_pq1.json")   # a track is its own reference
    if ref is not None:
        cmd += ["--reference", ref if ref == "none" else here(ref)]
    score = os.path.join(att.root, "score.json")
    rc = att.run("slam_run", cmd, timeout=sc.get("timeout_s", 1800))
    m = {"exit_code": rc}
    if not att.dry and os.path.isfile(score):
        with open(score, encoding="utf-8") as fh:
            m.update(json.load(fh))
    return m


def do_fake(sc, att, mach):
    runs = os.path.join(att.root, "runs")
    argv = [sys.executable, os.path.join(REPO, "onboard", "start_sequence.py")] + stack_args(sc, att, runs)
    rc = att.run("start_sequence", argv, timeout=sc.get("timeout_s", 900))
    m = {"exit_code": rc}
    if not att.dry:
        m.update(flight_metrics(run_made(runs, os.path.join(att.root, "start_sequence.log")), att))
    return m


def stop_sim(att):
    att.run("stop_sim", ["bash", os.path.join(SIM_TOOLS, "stop_sim.sh")], timeout=60)


def do_sim(sc, att, mach):
    s = sc["sim"]
    runs = os.path.join(att.root, "runs")
    if not att.dry:
        os.makedirs(runs, exist_ok=True)
    launch = ["ros2", "launch", "aigp_nodes", "gazebo.launch.py" if s["world"] == "gazebo" else "sim.launch.py",
              "fc:=" + s["fc"]]
    extra = []
    if s["world"] == "gazebo":
        launch += ["gui:=false", "look:=" + str(s.get("look", "venue")), "image:=gz",
                   "stage:=" + ("true" if s.get("stage") else "false")]
        if s.get("stage"):
            launch += ["stage_csv:=" + os.path.join(att.root, "stage.csv")]
    if s["fc"] == "betaflight":
        tree = mach["betaflight_lockstep"] if s["lockstep"] else mach["betaflight"]
        elf = os.path.join(tree, "obj", "main", "betaflight_SITL.elf")
        work = os.path.join(mach["sitl_configs"], s["sitl_config"])
        if not att.dry:
            for f, what in ((elf, "the SITL build"), (os.path.join(work, "eeprom.bin"), "the SITL's configuration")):
                if not os.path.isfile(f):
                    die(f"no {f} ({what}): run scenarios/setup_sim.yaml, or set local.yaml's betaflight* / sitl_configs")
        launch += ["sitl:=" + elf, "sitl_dir:=" + work, "plant_file:=" + os.path.join(REPO, s.get("plant_file", "tools/ros2/plant/gollum_plant.yaml"))]
        if s["lockstep"]:
            launch.append("lockstep:=true")
            extra += ["--sim-rtf", str(s.get("rtf", 0.5))]
    for k, v in (s.get("launch") or {}).items():
        val = ("true" if v else "false") if isinstance(v, bool) else v
        launch.append(f"{k}:={val}")
    if s.get("world_map"):              # the world's gates from this course map (gazebo.launch.py world_map:=); the scorers' truth too
        wm = os.path.expanduser(str(s["world_map"]))
        wm = wm if os.path.isabs(wm) else os.path.join(REPO, wm)
        launch.append("world_map:=" + wm)
        if not att.dry:
            shutil.copyfile(wm, os.path.join(att.root, "world_map.json"))     # sim/tools/simroot.course_map reads it
    launch.append("args:=" + q(stack_args(sc, att, runs, extra)))
    stop_sim(att)
    truth = os.path.join(att.root, "truth_gz.csv")
    rec = None
    if s.get("record_truth", True) and not att.dry:
        rec = subprocess.Popen(ros(mach, ["python3", os.path.join(SIM_TOOLS, "rec_truth.py"), truth]),
                               cwd=REPO, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                               start_new_session=True)
    elif s.get("record_truth", True):
        print(f"  [rec_truth] {q(['python3', 'sim/tools/rec_truth.py', truth])}  (beside the launch)")
    try:
        rc = att.run("launch", ros(mach, launch), timeout=sc.get("timeout_s", 880))
    finally:
        stop_sim(att)
        if rec:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(rec.pid, sig)
                    rec.wait(timeout=5)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue
    m = {"exit_code": rc}
    if att.dry:
        return m
    run = run_made(runs, os.path.join(att.root, "launch.log"))
    if run:
        b = os.path.basename(run)
        for suffix in (".csv", ".motors.csv"):
            src = truth[:-len(".csv")] + suffix
            if os.path.isfile(src):
                os.replace(src, os.path.join(att.root, "truth_" + b + suffix))
    m.update(flight_metrics(run, att, os.path.join(att.root, "truth_" + os.path.basename(run) + ".csv") if run else None))
    try:
        with open(os.path.join(att.root, "launch.log"), encoding="utf-8", errors="replace") as fh:
            m["strikes"] = sum("STRIKE" in ln for ln in fh)
    except OSError:
        pass
    if not run:
        return m
    if os.path.isfile(os.path.join(att.root, "stage.csv")):
        os.replace(os.path.join(att.root, "stage.csv"), os.path.join(att.root, "stage_" + b + ".csv"))
    checks = {}
    for k in sc.get("score") or []:
        arg = os.path.join(att.root, "truth_" + b + ".csv") if SCORERS[k] == "truth" else b
        name = "score_" + k
        rc_k = att.run(name, [sys.executable, os.path.join(SIM_TOOLS, k + ".py"), arg, "--root", att.root],
                       timeout=600)
        checks[k] = rc_k
        lines = att.tail(name, 40)
        if k == "gates":
            for ln in lines:
                g = re.search(r"summary: (\d+) forward crossings, (\d+) inside, least margin ([+-][\d.]+) m", ln)
                if g:
                    m.update(gates_forward=int(g.group(1)), gates_inside=int(g.group(2)), gate_margin_min_m=float(g.group(3)))
                    m["gates_outside"] = m["gates_forward"] - m["gates_inside"]
    m["checks"] = checks
    return m


def do_replay(sc, att, mach):
    r = sc.get("replay") or {}
    argv = [sys.executable, os.path.join(REPO, "tools", "replay", "run.py"), "check"] + [str(c) for c in r.get("cases") or []]
    if mach["flightlogs"]:
        argv += ["--flightlogs", mach["flightlogs"]]
    if r.get("keep"):
        argv += ["--keep", os.path.join(att.root, "replay")]
    rc = att.run("replay_check", argv, timeout=sc.get("timeout_s", 3600))
    return {"exit_code": rc, "tail": att.tail("replay_check", 5)}


def do_tests(sc, att, mach):
    results, failed = {}, 0
    for i, t in enumerate(sc["tests"]):
        p = os.path.join(REPO, t)
        if not os.path.exists(p):
            die(f"tests: no {t}")
        name = "test_%02d_%s" % (i + 1, re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_"))
        pytest = os.path.isdir(p)
        if not pytest:
            with open(p, encoding="utf-8", errors="replace") as fh:
                pytest = re.search(r"^\s*def test_", fh.read(), re.M) is not None
        if pytest:
            argv = py_with_paths(TEST_PATHS, None, ["-q", "-p", "no:cacheprovider", p], script=False)
        else:
            argv = py_with_paths(TEST_PATHS, p, [])
        rc = att.run(name, argv, timeout=sc.get("timeout_s", 1800))
        results[t] = {"rc": rc, "last": (att.tail(name, 1) or [""])[0][:200]}
        failed += rc != 0
    return {"exit_code": 0 if failed == 0 else 1, "failed": failed, "tests": results}


def do_setup(sc, att, mach):
    s = sc.get("setup") or {}
    builds = {"lockstep": mach["betaflight_lockstep"], "realtime": mach["betaflight"]}
    for b in s.get("betaflight") or []:
        if b not in builds:
            die(f"setup.betaflight: {b} -- lockstep | realtime")
        att.run("betaflight_" + b, ["bash", os.path.join(REPO, "tools", "betaflight", "build_sitl.sh"), "--dir", builds[b]]
                + (["--lockstep"] if b == "lockstep" else []), timeout=3600, check=True)
    for c in s.get("sitl_configs") or []:
        b = c.get("build", "lockstep")
        elf = os.path.join(builds[b], "obj", "main", "betaflight_SITL.elf")
        argv = [sys.executable, "-s", os.path.join(REPO, "tools", "betaflight", "sitl_setup.py"), "--drone", c.get("drone", "gollum"),
                "--sitl", elf, "--work", os.path.join(mach["sitl_configs"], c["name"])]
        argv += (["--lockstep"] if b == "lockstep" else []) + (["--dshot"] if c.get("dshot") else []) + (["--rate"] if c.get("rate") else [])
        att.run("sitl_config_" + c["name"], argv, timeout=600, check=True)
    if s.get("native"):
        nargs = [str(x) for x in (s.get("native_args") or [])]
        att.run("native", ["bash", os.path.join(REPO, "native", "build.sh"), *nargs, "all"], timeout=3600, check=True)
    if s.get("ros_ws"):
        cargs = [str(x) for x in (s.get("cmake_args") or [])]
        att.run("ros_ws", ["bash", os.path.join(REPO, "ros2_ws", "build.sh"), "--base", mach["ros_ws"],
                           *cargs, "--parallel-workers", str(s.get("ros_workers", 4))], timeout=3600, check=True)
    return {"exit_code": 0}


DO = {"slam": do_slam, "fake": do_fake, "sim": do_sim, "replay": do_replay, "tests": do_tests, "setup": do_setup}


# ------------------------------------------------------------------ judging
def judge(expect, m):
    """The reasons this attempt fails its expect: block ([] = a pass)."""
    bad = []
    if "exit_code" in expect and m.get("exit_code") != expect["exit_code"]:
        bad.append(f"exit {m.get('exit_code')} (want {expect['exit_code']})")
    if expect.get("phases"):
        got, i = m.get("phases") or [], 0
        for p in got:
            if i < len(expect["phases"]) and p == expect["phases"][i]:
                i += 1
        if i < len(expect["phases"]):
            bad.append(f"phases {' > '.join(got) or 'none'} (want {' > '.join(expect['phases'])} in that order)")
    if expect.get("land_reason") and expect["land_reason"] not in (m.get("land_reason") or ""):
        bad.append(f"LAND {m.get('land_reason')!r} (want {expect['land_reason']!r})")
    for k in expect.get("checks") or []:
        if (m.get("checks") or {}).get(k) != 0:
            bad.append(f"{k} {'did not run' if k not in (m.get('checks') or {}) else 'FAIL'}")
    for k, lim in (expect.get("max") or {}).items():
        v = m.get(k)
        if not isinstance(v, (int, float)) or v > lim:
            bad.append(f"{k} {v} (max {lim})")
    for k, lim in (expect.get("min") or {}).items():
        v = m.get(k)
        if not isinstance(v, (int, float)) or v < lim:
            bad.append(f"{k} {v} (min {lim})")
    return bad


SHOW = ("plan_rms_m", "yaw_rms_deg", "landmarks", "course_s", "airborne_s", "hover_alt_err_m", "hover_drift_m",
        "cross_track_rms_m", "cross_track_max_m",
        "gates_inside", "gates_forward", "gates_outside", "gate_margin_min_m", "strikes", "failed")


def line(m):
    out = []
    if m.get("land_reason") is not None:
        out.append(f"LAND {m['land_reason'][:60]!r}")
    out += [f"{k} {m[k]:.4g}" if isinstance(m[k], float) else f"{k} {m[k]}" for k in SHOW if isinstance(m.get(k), (int, float))]
    if m.get("checks"):
        out.append("checks " + " ".join(f"{k}:{'ok' if v == 0 else 'FAIL'}" for k, v in m["checks"].items()))
    return "  ".join(out)


def git_state():
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, timeout=30).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True,
                               text=True, timeout=60).stdout.strip() != ""
        return {"commit": head, "uncommitted_changes": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None}


def ws_stale(mach):
    """A warning when the ROS workspace is older than the C++ it is built from (a sim would fly old code)."""
    exe = os.path.join(mach["ros_ws"], "install", "aigp_nodes", "lib", "aigp_nodes", "sim_node")
    if not os.path.isfile(exe):
        return None
    built, newest, src = os.path.getmtime(exe), 0.0, None
    for top in ("native", os.path.join("ros2_ws", "src")):
        for d, _, fs in os.walk(os.path.join(REPO, top)):
            for f in fs:
                if f.endswith((".cpp", ".hpp", ".h", ".cu", "CMakeLists.txt")):
                    t = os.path.getmtime(os.path.join(d, f))
                    if t > newest:
                        newest, src = t, os.path.join(d, f)
    if newest > built:
        return f"{os.path.relpath(src, REPO)} is newer than the ROS workspace's build ({mach['ros_ws']}): rebuild it " \
               f"(scenarios/setup_sim.yaml) or the sim flies the old C++"
    return None


def stats(vals):
    v = sorted(vals)
    n = len(v)
    med = v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])
    return {"n": n, "min": v[0], "median": med, "max": v[-1]}


# ------------------------------------------------------------------ main
def scenario_files():
    """every scenario yaml of the repository, by path: scenarios/ then sim/scenarios/"""
    return [os.path.join(d, f) for d in (SCENARIOS, SIM_SCENARIOS) for f in sorted(os.listdir(d)) if f.endswith(".yaml")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scenario", nargs="?", help="the scenario yaml (scenarios/*.yaml, sim/scenarios/*.yaml)")
    ap.add_argument("--repeat", type=int, default=None, help="attempts, over the file's repeat:")
    ap.add_argument("--out", default=None, help="results root (else local.yaml's results:, else ~/aigp_results)")
    ap.add_argument("--dry-run", action="store_true", help="print each command, run nothing")
    ap.add_argument("--list", action="store_true", help="the scenarios in scenarios/ and sim/scenarios/ and what each is")
    a = ap.parse_args(argv)
    if a.list:
        for p in scenario_files():
            sc = load(p)
            print(f"{os.path.relpath(p, REPO).replace(os.sep, '/'):56s} {sc['kind']:7s} "
                  f"{(sc.get('description') or '').strip().splitlines()[0] if sc.get('description') else ''}")
        return 0
    if not a.scenario:
        ap.error("a scenario yaml, or --list")
    sc = load(a.scenario)
    mach = machine()
    where = platform_of(sc)
    if where == "linux" and os.name == "nt":
        return run_in_wsl(argv, a, mach)
    if where == "linux" and platform.system() != "Linux":
        die(f"{sc['name']} runs on Linux (platform: linux / kind: {sc['kind']}); this is {platform.system()}")
    repeat = a.repeat if a.repeat is not None else sc["repeat"]
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    top = os.path.join(os.path.expanduser(a.out) if a.out else mach["results"], sc["name"], stamp)
    print(f"scenario {sc['name']} ({sc['kind']}), {repeat} attempt(s) -> {top}" + ("  [dry run]" if a.dry_run else ""))
    warn = ws_stale(mach) if sc["kind"] == "sim" and not a.dry_run else None
    if warn:
        print("WARNING: " + warn)
    attempts, t0 = [], time.time()
    for i in range(1, repeat + 1):
        att = Attempt(os.path.join(top, "attempt_%02d" % i), a.dry_run)
        print(f"attempt {i}/{repeat}", flush=True)
        ts = time.time()
        try:
            m = DO[sc["kind"]](sc, att, mach)
        except ScenarioError as e:
            m = {"exit_code": None, "error": str(e)}
            print(e, flush=True)
        bad = [] if a.dry_run else judge(sc["expect"], m)
        if m.get("error"):
            bad.insert(0, m["error"])
        rec = {"attempt": i, "pass": not bad, "why": bad, "seconds": round(time.time() - ts, 1), "metrics": m, "steps": att.steps}
        attempts.append(rec)
        if not a.dry_run:
            with open(os.path.join(att.root, "attempt.json"), "w", encoding="utf-8") as fh:
                json.dump(rec, fh, indent=1, default=str)
            print(f"attempt {i}: {'PASS' if not bad else 'FAIL'}  {line(m)}" + ("" if not bad else "\n    why: " + "; ".join(bad)), flush=True)
        if m.get("error") and sc["kind"] == "setup":
            break
    if a.dry_run:
        return 0
    n_pass = sum(r["pass"] for r in attempts)
    want = float(sc["expect"].get("pass_rate", 1.0))
    agg = {}
    for k in SHOW:
        vals = [r["metrics"][k] for r in attempts if isinstance(r["metrics"].get(k), (int, float))]
        if vals:
            agg[k] = stats(vals)
    summary = {"scenario": sc, "file": os.path.abspath(a.scenario), "machine": mach, "host": platform.node(),
               "python": sys.version.split()[0], "git": git_state(), "started": stamp,
               "minutes": round((time.time() - t0) / 60, 1), "attempts": len(attempts), "passed": n_pass,
               "pass_rate": n_pass / len(attempts) if attempts else 0.0, "pass_rate_wanted": want, "metrics": agg,
               "results": [{k: r[k] for k in ("attempt", "pass", "why", "seconds")} for r in attempts]}
    os.makedirs(top, exist_ok=True)
    with open(os.path.join(top, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=str)
    print(f"\n{sc['name']}: {n_pass}/{len(attempts)} passed ({100.0 * summary['pass_rate']:.0f} %, wanted "
          f"{100.0 * want:.0f} %) in {summary['minutes']} min")
    for k, s in agg.items():
        print(f"  {k:20s} min {s['min']:<10g} median {s['median']:<10g} max {s['max']:<10g} (n {s['n']})")
    print(f"  results: {top}")
    return 0 if summary["pass_rate"] >= want else 1


if __name__ == "__main__":
    sys.exit(main())
