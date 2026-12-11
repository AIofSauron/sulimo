#!/usr/bin/env python3
"""The vision fusion's glue in C++ (native/eskf/fusion_host.cpp, _eskf15_native.FusionHost)
against StartSequence's own: the class the ROS estimator node owns, held to the Python that flew
0185.

    python3 -s onboard/test_fusion_native.py [SCENARIO ...] [--jobs N] [--flightlogs DIR]

The twin method again (onboard/test_guidance_native.py): every flight runs as it always does, on
the virtual clock, with the C++ estimator and map fusion (--native-est on) under the C++
sequencer (--native-seq on) and StartSequence's Python glue between them. Beside it a second C++
estimator and map fusion are fed the same IMU samples, FC attitudes and copies of the same frames
of sightings, driven by a FusionHost (seqlib.native_fusion.shadow). After every tick's fusion the
two are compared bit for bit: every `mapgate` and `assoc` record's values and types, the
`map_init`, `start_pose`, `camera_pitch`, `reloc` and `map_fixes` events and the refusal banners,
the landing the lost-fix rule asks for, the accepted ranged fixes, the pad's state (the pitch, its
frames, the start pose, the refusal) and the two filters' whole state (p, v, q, the biases, P).

The flights: the fake scenarios of onboard/test_seq_native.py and of the regression cases (the
fake map seen from the estimate: the pad's fixes, the start pose accepted, refused and
overridden, the camera pitch measured and refused, the vision outage with its relocalisation,
the lost-fix landing), and the recorded 0185 when the flight logs are at hand: the real
detector's sightings, the pad's pitch from gate 1, 166 s of fusion.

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
    import _eskf15_native  # noqa: E402
    import _sequencer_native  # noqa: E402,F401
    if not hasattr(_eskf15_native, "FusionHost"):
        raise ImportError("_eskf15_native has no FusionHost: rebuild (native/build.sh eskf)")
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
    # GPN's fusion options (seqlib.args --gate-map-preset gpn, 2026-11-08 port): the course hold with them, so the C++ glue
    # is held to the Python with the measured map term and floors, the row covariance, the mid-plane point, the near-field
    # rule and capture epochs; and with the per-opening map-error states (the `mapstate` records, the augmented filter)
    cs = [str(x) for x in cases["fake"]["course_hold"]]
    out["gpn_course"] = cs + ["--gate-map-preset", "gpn"]
    out["map_states_course"] = cs + ["--gate-map-main-sigma-hv", "measured", "--gate-map-states"]
    out["floors_states_course"] = cs + ["--gate-map-main-sigma-hv", "measured", "--gate-map-floors", "measured",
                                        "--gate-map-states"]
    common = [str(x) for x in cases["fake_common"]]
    return common, out


def one(name, flightlogs):
    """One flight with the twin beside it, in this process (the child of main)."""
    import run
    from seqlib import native_fusion, native_seq
    make = native_seq.make_class
    native_seq.make_class = lambda Base: native_fusion.shadow(make(Base))
    if name == REPLAY:
        out = tempfile.mkdtemp(prefix="fusion_twin_")
        code = run.run_one("replay", name, out, flightlogs, native=("est", "seq"))
    else:
        common, sc = scenarios()
        code = run.run_argv(common + sc[name] + ["--fake", "--native-est", "on", "--native-seq", "on"])
    print(f"[twin] {name}: {native_fusion.TICKS[0]} ticks compared, {native_fusion.FRAMES[0]} frames fused, exit {code}",
          flush=True)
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
    assert not bad, f"the C++ fusion glue differed from the Python's in {bad}"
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
