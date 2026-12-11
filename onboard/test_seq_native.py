#!/usr/bin/env python3
"""Stage 6 of the C++ port: the sequencer in C++ (native/sequencer, _sequencer_native; the face
seqlib.native_seq) against start_sequence.StartSequence, the sequencer that flew 0185.

    python3 -s onboard/test_seq_native.py [SCENARIO ...] [--jobs N] [--keep DIR]

Two kinds of check:

  * the paired flights. The regression baseline holds the C++ sequencer to fifteen flights
    (tools/replay/run.py check --native-seq). These are the flights the baseline does not have: a
    dry run, the bench and the watch, each scripted pilot, a service session of two flights, the
    hover law in ACRO and with the altitude profile, the circle, the sysid steps, the course's
    corridor landing, the lost-track rules, the course law raising, the refusals on the pad (the
    start pose, the camera pitch, the battery's cells, a mask that is never ready), the console
    modes. Each is flown twice on the virtual clock, with the Python sequencer and with
    --native-seq on, and every record of every topic -- each event's text, each `cmd` -- and every
    closed run's verdict must be equal: tools/replay/golden.py's comparison, the baseline's own.
  * the references by the numbers: hover_ref's altitude profile, the hover throttle at the
    battery's voltage, the speed cap, the dry run's fence report and the banner, called on both
    classes with the same inputs, the events they log compared too.

Linux / WSL with native/build.sh eskf sequencer; skips where they are not built.
"""
import argparse
import concurrent.futures
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client"), os.path.join(REPO, "tools", "replay")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import _eskf15_native  # noqa: E402,F401
    import _sequencer_native  # noqa: E402,F401
    SKIP = None
except ImportError as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module not built: {SKIP}", allow_module_level=True)

RUN = os.path.join(REPO, "tools", "replay", "run.py")

# every flight: the fake flights' common arguments of the regression cases (tools/replay/cases.yaml)
LEVEL = ["--law", "level", "--gate-source", "fake", "--camera", "off"]
HOVER = ["--law", "hover", "--gate-source", "fake", "--hover-throttle", "0.38", "--override-mask", "15", "--camera", "off"]
COURSE = ["--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38", "--override-mask", "15", "--camera", "off",
          "--gate-source", "fake", "--gate-map", "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff",
          "--hover-v-ref", "16.0"]
SCENARIOS = {
    "dry": LEVEL + ["--fake-pilot", "normal", "--dry-run"],
    "dry_hover": HOVER + ["--fake-pilot", "normal", "--fc-mode", "angle", "--dry-run", "--fence-xy", "0.01"],
    "bench": HOVER + ["--fake-pilot", "normal", "--fc-mode", "angle", "--bench"],
    "watch": LEVEL + ["--fake-pilot", "normal", "--watch", "3"],
    "override_first": LEVEL + ["--fake-pilot", "override_first"],
    "arm_early": LEVEL + ["--fake-pilot", "arm_early"],
    "armed_at_start": LEVEL + ["--fake-pilot", "armed_at_start"],
    "handback_reengage": LEVEL + ["--fake-pilot", "handback_reengage"],
    "guess_low": LEVEL + ["--fake-pilot", "normal", "--fake-hover-throttle", "0.42", "--hover-s", "15"],
    "angle_override": LEVEL + ["--fake-pilot", "normal", "--fake-angle", "override"],
    "two_flights": LEVEL + ["--fake-pilot", "normal", "--dry-run", "--service", "--max-flights", "2"],
    "cells_refused": LEVEL + ["--fake-pilot", "normal", "--cells", "6", "--max-session-s", "12"],
    "console_fail": LEVEL + ["--fake-pilot", "normal", "--fake-mask", "20", "--max-session-s", "12", "--console", "problems"],
    "hover_acro": HOVER + ["--fake-pilot", "normal", "--fc-mode", "acro"],
    "hover_manual": HOVER + ["--fake-pilot", "manual", "--fc-mode", "angle"],
    "hover_steps": HOVER + ["--fake-pilot", "normal", "--fc-mode", "angle", "--hover-alt-steps", "0.9,0.55",
                            "--hover-step-s", "1.5", "--hover-s", "10", "--fence-up", "1.2"],
    "circle": HOVER + ["--fake-pilot", "normal", "--fc-mode", "acro", "--circle-radius", "1", "--circle-speed", "0.5",
                       "--fence-xy", "8"],
    "circle_track": HOVER + ["--fake-pilot", "normal", "--fc-mode", "angle", "--circle-radius", "1", "--circle-speed", "0.5",
                             "--circle-mode", "track", "--fence-xy", "8"],
    "sysid": HOVER + ["--fake-pilot", "normal", "--fc-mode", "angle", "--sysid-arm", "fwd", "--sysid-hold-s", "1",
                      "--fence-xy", "8"],
    "fence_lands": HOVER + ["--fake-pilot", "normal", "--fc-mode", "angle", "--fence-xy", "0.01", "--hover-s", "4"],
    "course_angle": ["--law", "course", "--gate-source", "fake", "--fc-mode", "angle", "--hover-throttle", "0.38",
                     "--override-mask", "15", "--camera", "off", "--fence-xy", "30", "--fence-up", "6", "--max-flight-s", "400",
                     "--fake-pilot", "normal", "--course-stop-after-gate", "gate_2", "--course-timeout-s", "15"],
    "course_fly_on": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_2", "--course-timeout-s", "60",
                               "--fake-vision-drop", "3:11", "--course-corridor-m", "6", "--fence-margin-m", "3"],
    # 2026-11-18 (owner): no landing on lost fixes by default: blind from 3 s in for 90 s, the course flies on
    "course_lost_no_land": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_2", "--course-timeout-s", "40",
                                     "--fake-vision-drop", "3:90", "--course-corridor-m", "60", "--fence-margin-m", "30"],
    "course_hold_land": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_2", "--course-timeout-s", "60",
                                  "--course-lost", "hold", "--course-lost-max-s", "5", "--fake-vision-drop", "3:90",
                                  "--course-corridor-m", "60", "--fence-margin-m", "30"],
    "course_law_raises": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_2", "--course-timeout-s", "60",
                                   "--fake-course-raise-s", "3"],
    "console_quiet": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "15",
                               "--console", "problems"],
    "handback_pad": COURSE + ["--fake-pilot", "handback_pad", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "15"],
    "start_pose_refused": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10",
                                    "--start-max-d-m", "-1"],
    "start_pose_override": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10",
                                     "--start-max-d-m", "-1", "--no-start-pose-check"],
    "pad_pitch": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10",
                           "--camera-pitch", "pad", "--pad-camera-height", "-0.013", "--pad-pitch-iqr-deg", "1"],
    "pad_pitch_refused": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10",
                                   "--camera-pitch", "pad", "--pad-camera-height", "-0.013", "--pad-pitch-iqr-deg", "1",
                                   "--pad-pitch-max-deg", "0.001"],
    # --pad-pitch-mount-deg (2026-10-14): the window about the mount's own tilt, passed (-2 +- 1 holds the
    # fake's -2.8) and refused (25 +- 10 does not): the C++ FusionHost's check against the Python's
    "pad_pitch_mount": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10",
                                 "--camera-pitch", "pad", "--pad-camera-height", "-0.013", "--pad-pitch-iqr-deg", "1",
                                 "--pad-pitch-max-deg", "1", "--pad-pitch-mount-deg", "-2"],
    "pad_pitch_mount_refused": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1",
                                         "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height",
                                         "-0.013", "--pad-pitch-iqr-deg", "1", "--pad-pitch-mount-deg", "25"],
    # --camera-tilt-planned-deg (2026-11-21): the pad's tilt against the planned one, the C++ FusionHost's check against the Python's
    # (the fake measures about -2: planned 0 within 3 passes, planned 5 is refused)
    "pad_tilt_planned": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10",
                                  "--camera-pitch", "pad", "--pad-camera-height", "-0.013", "--pad-pitch-iqr-deg", "1",
                                  "--camera-tilt-planned-deg", "0", "--pad-tilt-tol-deg", "3"],
    "pad_tilt_planned_refused": COURSE + ["--fake-pilot", "normal", "--course-stop-after-gate", "gate_1",
                                          "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height",
                                          "-0.013", "--pad-pitch-iqr-deg", "1", "--camera-tilt-planned-deg", "5"],
    "max_flight": LEVEL + ["--fake-pilot", "normal", "--hover-s", "30", "--max-flight-s", "4"],
}


def common():
    import yaml
    with open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8") as fh:
        out = [str(x) for x in yaml.safe_load(fh)["fake_common"]]
    # start_sequence names no drone by itself (no calibration is guessed since the drone-naming rule): the cases' drone
    return out if "--drone" in out else ["--drone", "gollum"] + out


def fly(name, out, native):
    """One scenario on the virtual clock, its records as the baseline's canonical files."""
    argv = common() + SCENARIOS[name] + ["--fake"] + (["--native-seq", "on"] if native else [])
    r = subprocess.run([sys.executable, "-s", RUN, "argv", "--out", out, "--"] + argv, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    return r.returncode, (r.stdout + r.stderr)


def pair(name, root):
    import golden
    a, b = os.path.join(root, name, "python"), os.path.join(root, name, "cpp")
    ra, la = fly(name, a, False)
    rb, lb = fly(name, b, True)
    if not os.path.exists(os.path.join(a, "MANIFEST.json")) or not os.path.exists(os.path.join(b, "MANIFEST.json")):
        return name, [("-", f"no records: python exit {ra}, c++ exit {rb}: {(la if ra else lb).strip().splitlines()[-3:]}")], 0
    diffs = golden.compare(a, b)
    if ra != rb:
        diffs.append(("-", f"exit codes differ: python {ra}, c++ {rb}"))
    if not any(ln.startswith("[replay] argv") and "SequencerCore" in ln for ln in lb.splitlines()):
        diffs.append(("-", "the --native-seq flight did not fly the C++ sequencer"))
    import json
    rows = sum(f["rows"] for f in json.load(open(os.path.join(a, "MANIFEST.json")))["files"].values())
    phases = [ln.split("phase", 1)[1].split()[0] for ln in la.splitlines() if " phase " in ln]
    return name, diffs, rows, phases


def test_paired_flights(names=None, jobs=4, keep=None):
    names = list(names or SCENARIOS)
    root = keep or tempfile.mkdtemp(prefix="seq_native_")
    bad = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            for res in ex.map(lambda n: pair(n, root), names):
                name, diffs, rows = res[0], res[1], res[2]
                phases = res[3] if len(res) > 3 else []
                if diffs:
                    bad.append(name)
                    print(f"  DIFF {name}:")
                    for f, what in diffs:
                        print(f"      {f}: {what}")
                else:
                    seen = []
                    for p in phases:
                        if p not in seen:
                            seen.append(p)
                    print(f"  SAME {name}: {rows} records; {' '.join(seen)}")
        assert not bad, f"the C++ sequencer flew differently in {bad}"
    finally:
        if not keep and not bad:
            shutil.rmtree(root, ignore_errors=True)


# ------------------------------------------------------------------ by the numbers ---
class Log:
    def __init__(self):
        self.rows = []
        self.run_dir = None

    def event(self, kind, detail=""):
        self.rows.append((str(kind), str(detail)))

    def pub(self, *a):
        pass


def twins(extra):
    """The Python sequencer and the C++ one on the same options, nothing opened."""
    import start_sequence as ss
    from seqlib import native_seq
    argv = common() + LEVEL + ["--fake"] + extra
    out = []
    for cls in (ss.StartSequence, native_seq.make_class(ss.StartSequence)):
        s = cls(ss.parse_args(list(argv), ap=ss.build_parser(ss.__doc__)))
        s.log = Log()
        out.append(s)
    return out


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (a != a and b != b)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def test_hover_ref():
    rng = random.Random(4)
    for steps in ("0.9,0.55", "1.0", "0.7,0.8,0.9,0.65", "0.6"):
        p, c = twins(["--law", "hover", "--hover-throttle", "0.38", "--override-mask", "15", "--hover-alt-steps", steps,
                      "--hover-step-s", "0.7", "--fence-up", "3", "--climb-mps", "0.31", "--descent-mps", "0.27"])
        t = 1000.0
        for s in (p, c):
            s.phase = "HOVER"
            s.z_ref_up = 0.6
        for k in range(4000):
            dt = rng.choice([0.02, 0.02, 0.021, 0.019, 0.1, 0.001])
            t += dt
            zp, zc = p.hover_ref(t, dt), c.hover_ref(t, dt)
            assert same(zp, zc), (steps, k, zp, zc)
            p.z_ref_up, c.z_ref_up = zp, zc
            assert same(p.vz_ref(), c.vz_ref()) and p._step_i == c._step_i and same(p._step_t, c._step_t), (steps, k)
            if k % 500 == 0:
                for ph in ("TAKEOFF", "LAND", "COURSE", "HOVER"):
                    p.phase = c.phase = ph
                    assert same(p.vz_ref(), c.vz_ref()), ph
        assert p.log.rows == c.log.rows and (len(p.log.rows) > 3 or steps == "0.6"), (steps, len(p.log.rows))
    p, c = twins([])
    for s in (p, c):
        s.phase, s.z_ref_up = "HOVER", 0.3
    assert same(p.hover_ref(5.0, 0.02), c.hover_ref(5.0, 0.02)) and same(p.vz_ref(), c.vz_ref())


class Poller:
    def __init__(self):
        self.last = {}


def test_hover_throttle_and_caps():
    rng = random.Random(9)
    for extra in (["--hover-v-ref", "16.0", "--hover-throttle", "0.38"], ["--hover-throttle", "0.3"],
                  ["--hover-v-ref", "23.2", "--hover-throttle", "0.236", "--hover-v-exp", "0.8", "--hover-v-tau-s", "2"],
                  ["--law", "course", "--hover-throttle", "0.38", "--override-mask", "15", "--gate-map",
                   "--hover-v-ref", "16.0", "--v-cap", "2.0", "--v-cap-s", "0.3"]):
        p, c = twins(extra)
        p.poller, c.poller = Poller(), Poller()
        t = 2000.0
        for k in range(3000):
            t += rng.choice([0.02, 0.02, 0.05])
            ph = rng.choice(["RAMP", "TAKEOFF", "HOVER", "COURSE", "LAND", "WAIT_ARM"])
            thr = rng.choice([0.0, 0.2, 0.3, 0.5])
            if rng.random() < 0.2:
                bat = (t - rng.choice([0.0, 0.3]), {"voltage_v": rng.choice([0.0, None, 15.1, 16.4, 22.0, 3.0, 40.0])})
                p.poller.last["battery"] = c.poller.last["battery"] = bat
            for s in (p, c):
                s.phase, s.thr = ph, thr
            up, uc = p.hover_throttle_now(t), c.hover_throttle_now(t)
            assert same(up, uc), (extra, k, up, uc)
            assert same(p.v_bat_f, c.v_bat_f) and same(p._v_bat_t, c._v_bat_t) and same(p._loaded_t, c._loaded_t), (extra, k)
            speed = rng.choice([0.0, 1.9, 2.0, 2.01, 3.5, 9.0, float("nan")])
            assert same(p.v_cap_exceeded(speed, t), c.v_cap_exceeded(speed, t)), (extra, k, speed)
            assert same(p.v_cap(), c.v_cap()) and same(p._v_over_since, c._v_over_since)


def test_tilt_kill():
    """The tilt kill's bar and persistence (--max-tilt-deg, --max-tilt-persist-s): the flown single sample, and a
    racing simulator's 70 deg held 0.1 s, by the numbers and on random readings, the two classes alike."""
    # the flown kill: the first reading over 60 kills, held 0 s; 60.0 itself does not
    p, c = twins([])
    for s in (p, c):
        assert s.tilt_exceeded(60.0, 10.0) is None and s.tilt_exceeded(None, 10.01) is None
        assert s.tilt_exceeded(float("nan"), 10.02) is None
        assert same(s.tilt_exceeded(60.5, 10.03), (60.5, 0.0)), s.tilt_exceeded(60.5, 10.04)
    # the racing kill: 75 deg for 0.08 s does not kill; held 0.1 s it does; a reading back under the bar clears it
    p, c = twins(["--max-tilt-deg", "70", "--max-tilt-persist-s", "0.1", "--sim-lift-bounds"])
    for s in (p, c):
        t = [20.0 + 0.02 * k for k in range(12)]
        got = [s.tilt_exceeded(75.0, x) for x in t[:5]]          # 20.00 .. 20.08: under the 0.1 s
        assert got == [None] * 5, got
        assert s.tilt_exceeded(69.9, t[5]) is None and s._tilt_over_since is None
        got = [s.tilt_exceeded(80.0, x) for x in (20.5, 20.55, 20.59, 20.61)]   # over from 20.5
        assert got[:3] == [None] * 3 and same(got[3][0], 80.0) and abs(got[3][1] - 0.11) < 1e-9, got
    rng = random.Random(13)
    for extra in ([], ["--max-tilt-deg", "70", "--max-tilt-persist-s", "0.1", "--sim-lift-bounds"],
                  ["--max-tilt-deg", "65", "--max-tilt-persist-s", "0.25", "--sim-lift-bounds"]):
        p, c = twins(extra)
        t, n_kill, n_over, tilt = 3000.0, 0, 0, 10.0
        for k in range(4000):
            t += rng.choice([0.02, 0.02, 0.01, 0.05])
            if rng.random() < 0.3:        # readings that hold a while, so a persistence is reached as well as not
                tilt = rng.choice([None, float("nan"), 10.0, 59.9, 60.0, 60.1, 64.9, 65.0, 69.9, 70.0, 70.1, 75.0, 90.0, 170.0])
            op, oc = p.tilt_exceeded(tilt, t), c.tilt_exceeded(tilt, t)
            assert same(op, oc), (extra, k, tilt, op, oc)
            assert same(p._tilt_over_since, c._tilt_over_since), (extra, k)
            n_kill += op is not None
            n_over += tilt is not None and tilt > p.a.max_tilt_deg
        # every reading over the bar kills with no persistence; with one, some do and some do not
        assert (n_kill == n_over) if not extra else (50 < n_kill < n_over), (extra, n_kill, n_over)


TRACES = os.path.join(HERE, "tilt_traces")


def _trace(name):
    """(t, the sequencer's tilt max(|roll|, |pitch|)) of a recorded trace in onboard/tilt_traces/"""
    out = []
    for line in open(os.path.join(TRACES, name)):
        if line[:1].isdigit():
            t, r, p = (float(x) for x in line.split(","))
            out.append((t, max(abs(r), abs(p))))
    return out


def _first_kill(s, trace):
    for t, tilt in trace:
        o = s.tilt_exceeded(tilt, t)
        if o is not None:
            return t, o[0], o[1]
    return None


def test_tilt_kill_on_recorded_traces():
    """The racing simulator's kill (70 deg held 0.1 s, runs/gazebo_racing_line_50deg.yaml) on what has been flown,
    the two classes alike: Gollum's collision on run 0135 trips it, 0.119 s after the flown single-sample kill and
    at 73 deg (the board killed at 64, 110.097 s); the racing line's most tilted completed graph flight (115 of them,
    rung 1, both lines and drag ends: line50 at the low end, disturbed, 0.9 pace, 54.2 deg on the kill's own measure)
    trips neither."""
    racing = ["--max-tilt-deg", "70", "--max-tilt-persist-s", "0.1", "--sim-lift-bounds"]
    crash = _trace("gollum_0135_collision.csv")
    line = _trace("sim_racing_line_peak.csv")
    p, c = twins([])
    for s in (p, c):
        k = _first_kill(s, crash)
        assert k is not None and abs(k[0] - 110.085) < 1e-9 and abs(k[1] - 63.9) < 1e-9 and k[2] == 0.0, k
    p, c = twins(racing)
    for s in (p, c):
        k = _first_kill(s, crash)
        assert k is not None and abs(k[0] - 110.204) < 1e-9 and abs(k[1] - 73.4) < 1e-9 and abs(k[2] - 0.101) < 1e-6, k
    peak = max(x for _, x in line)
    assert 50.0 < peak < 60.0, peak               # the line's own peak, under the flown bar as well
    for extra in ([], racing):
        p, c = twins(extra)
        for s in (p, c):
            assert _first_kill(s, line) is None, (extra, peak)


def test_phase_machine_text():
    """set_phase, warn_once, kill, request_land and cut: the same events in the same order."""
    class Tx:
        def __init__(self):
            self.sent = []

        def set_control(self, *a):
            self.sent.append(a)

        def beat(self, t):
            pass

        def guard_state(self, *a):
            pass
    p, c = twins([])
    for s in (p, c):
        s.tx = Tx()
    script = [("set_phase", ("PREFLIGHT",)), ("set_phase", ("PREFLIGHT", "again")), ("set_phase", ("WAIT_ARM", "ready")),
              ("warn_once", ("k", "first")), ("warn_once", ("k", "second")), ("request_land", ("not flying",)),
              ("set_phase", ("HOVER",)), ("request_land", ("battery 13.10 V",)), ("request_land", ("again",)),
              ("cut", ("touchdown",)), ("kill", ("tilt 71 deg > 60.0",)), ("kill", ("twice",)),
              ("set_phase", ("DONE", ""))]
    for name, args in script:
        getattr(p, name)(*args), getattr(c, name)(*args)
        assert p.phase == c.phase and p.killed == c.killed and p.land_reason == c.land_reason and same(p.thr, c.thr), name
    assert p.log.rows == c.log.rows and len(p.log.rows) == 9, (p.log.rows, c.log.rows)
    assert p.tx.sent == c.tx.sent == [(0.0, 0.0, 0.0, 0.0)]


TESTS = (test_hover_ref, test_hover_throttle_and_caps, test_tilt_kill, test_tilt_kill_on_recorded_traces, test_phase_machine_text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="scenarios (default: all)")
    ap.add_argument("--jobs", type=int, default=4, help="flights at once")
    ap.add_argument("--keep", help="leave every flight's files here")
    a = ap.parse_args()
    if SKIP:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for t in TESTS:
        try:
            t()
            print("PASS", t.__name__)
        except AssertionError as e:
            import traceback
            fails += 1
            where = traceback.extract_tb(e.__traceback__)[-1]
            print("FAIL", t.__name__, f"line {where.lineno}: {where.line}:", str(e)[:2000])
    try:
        test_paired_flights(a.names, a.jobs, a.keep)
        print("PASS test_paired_flights")
    except AssertionError as e:
        fails += 1
        print("FAIL test_paired_flights", str(e)[:2000])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
