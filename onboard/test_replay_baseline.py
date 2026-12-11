#!/usr/bin/env python3
"""The stack that flew 0185 still computes its regression baseline: the fake flights of
tools/replay/cases.yaml flown again on the virtual clock and compared file for file, bit for bit,
with regression/baseline/ (docs/testing/replay.md).

    python3 onboard/test_replay_baseline.py              the fake flights (about two minutes)
    python3 onboard/test_replay_baseline.py --all        and the recorded runs (--flightlogs DIR, else
                                                         `flightlogs:` in local.yaml; tools/localcfg.py)
    python3 onboard/test_replay_baseline.py manual tilt  a few by name
    python3 onboard/test_replay_baseline.py --native-fc  with the FC link in C++ (stage 1), against
                                                         the same baseline; --native-est, --native-ctl,
                                                         --native-det, --native-log and --native-seq the
                                                         same way (run.py check's switches), and together

This is what the C++ port's stages are held to (docs/architecture/cpp-port-and-ros2.md): a change
that moves any number the sequence publishes fails here, and a change that is meant to move them
re-writes the baseline (`tools/replay/run.py baseline`) in the same commit, saying why. Bit identity
holds on the machine the baseline was made on (its MANIFEST.json names the Python and numpy);
anywhere else this skips, exit 0.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUN = os.path.join(REPO, "tools", "replay", "run.py")
BASE = os.path.join(REPO, "regression", "baseline")


def main(argv):
    import numpy as np
    import yaml
    with open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8") as fh:
        cases = yaml.safe_load(fh)
    want_all = "--all" in argv
    flightlogs = []
    if "--flightlogs" in argv:                       # handed on to run.py, which else reads local.yaml
        i = argv.index("--flightlogs")
        if i + 1 >= len(argv):
            print("FAIL --flightlogs takes a directory")
            return 1
        flightlogs = argv[i:i + 2]
        argv = argv[:i] + argv[i + 2:]
    names = [a for a in argv if not a.startswith("--")]
    if not names:
        names = list(cases.get("fake", {})) + (list(cases.get("replay", {})) if want_all else [])
    # the baseline's platform: the first case's manifest says what it was computed on
    env = None
    for n in names:
        m = os.path.join(BASE, n, "MANIFEST.json")
        if os.path.exists(m):
            env = json.load(open(m, encoding="utf-8"))["case"]["env"]
            break
    if env is None:
        print("FAIL no baseline in regression/baseline/ for", names)
        return 1
    if sys.platform != "linux" or np.__version__ != env["numpy"]:
        print(f"SKIP the baseline is bit-exact on {env['release']} with numpy {env['numpy']}; "
              f"this is {sys.platform} with numpy {np.__version__}")
        return 0
    native = [s for s in ("--native-fc", "--native-est", "--native-ctl", "--native-det", "--native-log",
                          "--native-seq") if s in argv]
    # -s: no user site, here and in the children run.py starts (its own -s)
    r = subprocess.run([sys.executable, "-s", RUN, "check"] + native + flightlogs + names)
    print(("PASS" if r.returncode == 0 else "FAIL") + f" replay baseline{' (' + ' '.join(native) + ')' if native else ''}: "
          f"{', '.join(names)}")
    return r.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
