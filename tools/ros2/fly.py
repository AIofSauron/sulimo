#!/usr/bin/env python3
"""Fly the regression's fake cases in the ROS 2 graph and compare each with the baseline (stage R4
of docs/architecture/cpp-port-and-ros2.md).

    source ~/aigp_ros2/install/setup.bash          # the built workspace (ros2_ws/build.sh)
    python3 -s tools/ros2/fly.py normal --out /tmp/ros_runs
    python3 -s tools/ros2/fly.py all --out /tmp/ros_runs [--sink rosbag2]
    python3 -s tools/ros2/fly.py replay gollum_0185 --out /tmp/ros_runs      # a recorded run, real time

A case is tools/replay/cases.yaml's: the same command line the baseline was recorded with
(`fake_common` + the case's own options + --fake). It becomes a configuration bundle
(tools/ros2/bundle.py) and a launch of sim.launch.py: the simulator node in place of the FC link
and the camera, the scripted pilot of --fake-pilot, the case's fault (link_loss, link_silent,
stall, key) injected by the simulator. The flight runs on the wall clock, so a case takes as long
as it flies (20 to 90 s).

For each case, under OUT/<case>/: bundle.json, console.txt, runs/NNNN_<name>/ (flight.aigplog,
events.txt, meta.json; bag/ and csv/ with --sink rosbag2), and the comparison's table
(tools/ros2/compare.py) on the console and in compare.txt.
"""
import argparse
import os
import shutil
import subprocess
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import compare as cmp  # noqa: E402


def cases():
    with open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8") as f:
        c = yaml.safe_load(f)
    out = {}
    for name, v in c["fake"].items():
        v = v if isinstance(v, dict) else {"args": v}
        out[name] = dict(args=list(c["fake_common"]) + [str(x) for x in v["args"]] + ["--fake"],
                         faults=v.get("faults", []), end_s=float(v.get("end_s", 0)))
    return out


def replay_cases():
    with open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f).get("replay", {})


def fly_replay(name, case, out, sink, flightlogs):
    """A recorded run through the graph (replay.launch.py), compared like a fake case."""
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import localcfg
    run = os.path.join(localcfg.flightlogs(flightlogs), case["run"])
    d = os.path.join(out, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "runs"))
    bundle = os.path.join(d, "bundle.json")
    # --console all: the comparison reads every check from the console
    argv = [str(x) for x in case["args"]] + ["--runs-dir", os.path.join(d, "runs"), "--console", "all"]
    subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", bundle, "--"] + argv, check=True,
                   cwd=REPO, stdout=subprocess.DEVNULL)
    fc = case["fc"]
    # detector_mode:=none (no mode; Humble refuses an empty value): the graph the case's bundle was made for (the launch's default is ml_gsc (since 2026-11-12; v3_gsc for a few hours on 2026-11-23), which
    # refuses a bundle made for another mode)
    cmd = ["ros2", "launch", "aigp_nodes", "replay.launch.py", f"bundle:={bundle}", "detector_mode:=none", f"sink:={sink}", f"run:={run}",
           "box_ids:=" + ",".join(str(x) for x in fc["box_ids"]), "rc_tuning:=" + ",".join(str(x) for x in fc["rc_tuning"]),
           f"sensor_flags:={fc['sensor_flags']}", f"pid_profile:={fc['pid_profile']}",
           f"first_frame:={case.get('video', {}).get('first_frame', -1)}"]
    with open(os.path.join(d, "console.txt"), "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    lines = []
    rows = cmp.compare(d, name, out=lines.append, plant=False)
    if code:
        lines.append(f"  launch   exit {code}")
    with open(os.path.join(d, "compare.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return code == 0 and not any(v == "DIFF" for _, v, _ in rows)


def fault_arg(faults):
    if not faults:
        return ""
    if len(faults) > 1:
        raise SystemExit("fly.py: one fault a case (the simulator's `fault` parameter)")
    f = faults[0]
    extra = f.get("seconds", f.get("key"))
    return ":".join(str(x) for x in [f["kind"], f["phase"], f["after_s"]] + ([extra] if extra is not None else []))


def fly(name, case, out, sink, timeout_s):
    d = os.path.join(out, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "runs"))
    bundle = os.path.join(d, "bundle.json")
    argv = case["args"] + ["--runs-dir", os.path.join(d, "runs")]
    subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", bundle, "--"] + argv, check=True,
                   cwd=REPO, stdout=subprocess.DEVNULL)
    cmd = ["ros2", "launch", "aigp_nodes", "sim.launch.py", f"bundle:={bundle}", f"sink:={sink}"]
    if case["faults"]:
        cmd.append(f"fault:={fault_arg(case['faults'])}")
    with open(os.path.join(d, "console.txt"), "w", encoding="utf-8") as f:
        try:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=timeout_s).returncode
        except subprocess.TimeoutExpired:
            code = -1
    if sink == "rosbag2":
        import bag_to_csv
        runs = os.path.join(d, "runs")
        for run in sorted(os.listdir(runs)):
            if os.path.isdir(os.path.join(runs, run, "bag")):
                bag_to_csv.export(os.path.join(runs, run, "bag"), os.path.join(runs, run, "csv"))
    lines = []
    rows = cmp.compare(d, name, out=lines.append)
    if code:
        lines.append(f"  launch   {'TIMEOUT' if code < 0 else 'exit ' + str(code)}")
    with open(os.path.join(d, "compare.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return code == 0 and not any(v == "DIFF" for _, v, _ in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case", nargs="+", help="fake case names, or `all`; or `replay CASE` for a recorded run")
    ap.add_argument("--flightlogs", help="the recorded runs' root, for `replay` (default: local.yaml's flightlogs)")
    ap.add_argument("--out", required=True, help="where the cases' directories go")
    ap.add_argument("--sink", default="aigplog", choices=["aigplog", "rosbag2"], help="the logger's sink")
    ap.add_argument("--timeout-s", type=float, default=240.0, help="give up on a case's launch after this long")
    a = ap.parse_args(argv)
    if shutil.which("ros2") is None:
        raise SystemExit("fly.py: no `ros2` on the PATH: source the built workspace first "
                         "(source <base>/install/setup.bash; ros2_ws/build.sh says where)")
    out = os.path.abspath(os.path.expanduser(a.out))
    if a.case[0] == "replay":
        rc = replay_cases()
        names = a.case[1:] or list(rc)
        ok = [fly_replay(n, rc[n], out, a.sink, a.flightlogs) for n in names]
        return 0 if all(ok) else 1
    all_cases = cases()
    names = list(all_cases) if a.case == ["all"] else a.case
    for n in names:
        if n not in all_cases:
            raise SystemExit(f"fly.py: no fake case {n!r} ({', '.join(all_cases)})")
    out = os.path.abspath(os.path.expanduser(a.out))
    ok = [fly(n, all_cases[n], out, a.sink, a.timeout_s) for n in names]
    print(f"{sum(ok)} of {len(ok)} case(s) with no DIFF", flush=True)
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
