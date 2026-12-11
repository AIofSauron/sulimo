#!/usr/bin/env python3
"""The laws' glue in C++ (native/control/guidance.cpp, _control_native.Guidance) against
StartSequence's own: the class the ROS guidance node owns, held to the Python that flew 0185.

    python3 -s onboard/test_guidance_native.py [SCENARIO ...] [--jobs N] [--flightlogs DIR]

The twin method (flight_client/test_detector_frame_native.py's): every flight runs as it always
does -- the Python laws and the Python glue fly it, on the virtual clock, under the C++ sequencer
(--native-seq on, whose host methods are where the glue is called) -- and beside it a C++
Guidance with its own second set of laws is driven through the same calls (seqlib.native_guidance.
shadow). After every call the two are compared bit for bit: the sticks and the throttle of each
tick, every `alt`, `hover` and `course` record's values and types, the `yaw_gate`, `course_hold`
and `course_resume` events' text, and the state of the level law, the hover law, the tracker and
its progress, the feed-forward and the hold. A difference ends the flight.

The flights: the fake scenarios of onboard/test_seq_native.py and of the regression cases
(the level law, the hover law in ACRO and ANGLE, the altitude profile, the circle both ways, the
sysid steps, the course with its yaw handoff, the lost-track hold resumed and landed, the course
law raising, the handbacks), and the recorded 0185 when the flight logs are at hand (local.yaml
or --flightlogs): the course law on the real flight's estimate.

Linux / WSL with native/build.sh eskf control sequencer; skips where they are not built.
"""
import argparse
import concurrent.futures
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client"), os.path.join(REPO, "tools", "replay"),
           os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import _eskf15_native  # noqa: E402,F401
    import _sequencer_native  # noqa: E402,F401
    import _control_native  # noqa: E402
    if not hasattr(_control_native, "Guidance"):
        raise ImportError("_control_native has no Guidance: rebuild (native/build.sh control)")
    SKIP = None
except ImportError as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

REPLAY = "gollum_0185"


def scenarios():
    import yaml
    import test_seq_native as tsn
    with open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8") as fh:
        cases = yaml.safe_load(fh)
    out = dict(tsn.SCENARIOS)
    for name, f in cases["fake"].items():
        if isinstance(f, dict):
            continue                    # the fault cases: the harness injects them by case
        out.setdefault("case_" + name, [str(x) for x in f])
    common = [str(x) for x in cases["fake_common"]]
    return common, out


def one(name, flightlogs):
    """One flight with the twin beside it, in this process (the child of main)."""
    import run
    from seqlib import native_guidance, native_seq
    make = native_seq.make_class
    native_seq.make_class = lambda Base: native_guidance.shadow(make(Base))
    if name == REPLAY:
        out = tempfile.mkdtemp(prefix="guidance_twin_")
        code = run.run_one("replay", name, out, flightlogs, native=("seq",))
    else:
        common, sc = scenarios()
        code = run.run_argv(common + sc[name] + ["--fake", "--native-seq", "on"])
    print(f"[twin] {name}: {native_guidance.TICKS[0]} ticks compared, exit {code}", flush=True)
    return 0


def spawn(name, flightlogs):
    cmd = [sys.executable, "-s", os.path.abspath(__file__), "--one", name]
    if flightlogs:
        cmd += ["--flightlogs", flightlogs]
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    lines = (r.stdout + r.stderr).strip().splitlines()
    twin = [ln for ln in lines if ln.startswith("[twin]")]
    if r.returncode == 0 and twin:
        return name, True, twin[-1]
    tail = [ln for ln in lines if "AssertionError" in ln or "Error" in ln][-3:] or lines[-3:]
    return name, False, " | ".join(tail)[:1500]


def have_replay(flightlogs):
    try:
        import localcfg
        root = os.path.expanduser(localcfg.flightlogs(flightlogs))
    except (ImportError, SystemExit, OSError):
        return False
    return os.path.exists(os.path.join(root, "gollum", "0185_auto", "camera.mkv"))


def test_twin_flights(names=None, jobs=4, flightlogs=None):
    _common, sc = scenarios()
    names = list(names or (list(sc) + ([REPLAY] if have_replay(flightlogs) else [])))
    bad, ticks = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        for name, ok, line in ex.map(lambda n: spawn(n, flightlogs), names):
            print(("  SAME " if ok else "  DIFF ") + (line if ok else f"{name}: {line}"), flush=True)
            if ok:
                ticks += int(line.split(":")[1].split()[0])
            else:
                bad.append(name)
    assert not bad, f"the C++ glue differed from the Python's in {bad}"
    assert ticks > 5000 or len(names) < 30, ticks
    return ticks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="scenarios (default: all, and the recorded 0185 when it is at hand)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--flightlogs", help="the recorded runs' root (default: local.yaml's `flightlogs:`)")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if SKIP:
        print("SKIP", SKIP)
        return 0
    if a.one:
        return one(a.one, a.flightlogs)
    try:
        n = test_twin_flights(a.names, a.jobs, a.flightlogs)
        print(f"PASS test_twin_flights ({n} ticks compared)")
        return 0
    except AssertionError as e:
        print("FAIL test_twin_flights", str(e)[:2000])
        return 1


if __name__ == "__main__":
    sys.exit(main())
