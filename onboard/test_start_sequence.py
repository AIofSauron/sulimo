#!/usr/bin/env python3
"""start_sequence.py against its fake FC and scripted pilot. No hardware, about a minute.

    python3 test_start_sequence.py [OPTIONS] [SCENARIO ...]

    --virtual-clock   every scenario flown by tools/replay/run.py on the virtual clock
    --native-fc       ... with the FC link in C++ (--native-fc on)
    --native-est      ... with the estimator in C++ (--native eskf --native-est on)
    --native-ctl      ... with the control laws in C++ (--native-ctl on)
    --native-log      ... with the logging in C++ (--native-log on)
    --native-seq      ... with the sequencer in C++ (--native-seq on)

Options, not environment variables (AIGP_VIRTUAL_CLOCK, AIGP_NATIVE_FC, AIGP_NATIVE_EST and
AIGP_NATIVE_CTL until 2026-10-02): the stack and its tests read none.

1. The override-config check on Gollum's aux table (the 2026-09-22 dump 0185 read): mask 11,
   15, 31, and one that covers the override switch.
2. Every pilot scenario, each in its own process and run directory, checked from the
   console, events.txt, meta.json and flight.aigplog: the pilot arms, the override edge
   engages, nothing is sent before the verdict passes, handback stops the stream, a
   manual flight is logged and never engaged, a restart while armed sends nothing, a
   bad mask never gets ready, two flights in one service session, and the camera's
   pre-roll video (videotestsrc) when GStreamer has x264enc.

This repository (AIGP-PQ2, 2026-09-24) is the course flight and its defaults are what Gollum
0185 flew: --law course, --gate-source camera, --gate-map ON (a store_true whose default is
True: there is no --no-gate-map, so every fake flight here fuses the fake map), --native both,
--native-cuda require, --cells 6, kx 4 / kv 2.5, slew 25 deg/s, corridor 4 m, fence margin 3 m.
FAST below says what the laptop lacks (no C++, no CUDA, a 4S fake pack); LEVEL puts a scenario
back on the level law with the fake map where the sequence, not the course, is what it checks.
The single-gate scenarios (gate_hold*, gate_pad_*, gate_fuse, bench, circle_gate, pad_pitch_gate)
and the hover / level / circle / gate_hold profile flights went with the profiles this
repository does not carry (docs/history/provenance.md); course_plan went with pq1_yaw_plan.json.
"""
import concurrent.futures
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import hover_controller as hc               # noqa: E402
import start_sequence as ss                  # noqa: E402
from topic_log import iter_records           # noqa: E402

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


# 1. override config ----------------------------------------------------------------------
dump = glob.glob(os.path.join(HERE, "fc_config", "gollum", "*", "dump_all.txt"))   # 2026-09-22_1_acclpf10, the dump 0185 read
aux_text = open(sorted(dump)[0], encoding="utf-8").read() if dump else (
    "aux 0 0 0 1600 2100 0 0\naux 4 50 4 1700 2100 0 0\naux 5 0 0 900 900 0 0\n")
ranges = ss.parse_aux(aux_text)
chk(any(r[1] == ss.MODE_ARM and r[2] == 0 for r in ranges), "aux table: ARM on AUX1 found", str(ranges))
chk(not any(r[3] == r[4] for r in ranges), "aux table: unused 900-900 slots skipped")
ok, d = ss.check_override_config(11, ranges, 4)
chk(not ok and "does not cover throttle" in d, "mask 11 (the FC's old default: roll, pitch, yaw) fails: no throttle", d)
ok, d = ss.check_override_config(4, ranges, 4)
chk(ok and "throttle)" in d, "mask 4 (throttle only, receiver channels) passes when 4 is expected", d)
ok, d = ss.check_override_config(8, ranges, 4)
chk(not ok and "does not cover throttle" in d, "mask 8 fails: bit 3 is yaw (Bilbo runs 0020, 0022)", d)
ok, d = ss.check_override_config(15, ranges, 4)
chk(not ok and "expected 4" in d, "mask 15 fails when throttle-only is expected", d)
ok, d = ss.check_override_config(15, ranges, 15)
chk(ok, "mask 15 passes when 15 is expected (--override-mask 15)", d)
ok, d = ss.check_override_config(4 | 16, ranges, 4)
chk(not ok and "ARM" in d, "mask covering AUX1 fails: the pilot's ARM", d)
ok, d = ss.check_override_config(4 | (1 << (ss.FN_AUX1 + 4)), ranges, 4)
chk(not ok and "OVERRIDE" in d, "mask covering AUX5 fails: the override switch", d)
ok, d = ss.check_override_config(4, [r for r in ranges if r[1] != ss.MODE_MSP_OVERRIDE], 4)
chk(not ok, "no override range fails", d)
if dump:
    mask, text = ss.read_dump_config(sorted(dump)[0])
    chk(mask == 15 and ss.parse_aux(text) == ranges,
        "read_dump_config: Gollum's 2026-09-22 dump reads mask 15 (all four sticks, what 0185 flew)", str(mask))
    chk(ss.resolve_fc_dump("gollum")[0] is not None, "resolve_fc_dump finds Gollum's only dump", str(ss.resolve_fc_dump("gollum")))

# 1a. the shipped settings file loads, for the one drone here ---------------------------------
# (bilbo and frodo left autonomy.yaml on 2026-09-24: a Gollum repository, docs/history/provenance.md)
for drone in ("gollum",):
    try:
        a = ss.parse_args(["--drone", drone])
        chk(a.config_used and a.fc_mode == "angle" and a.override_mask == 15 and a.law == "course"
            and a.hover_throttle == 0.215,
            f"autonomy.yaml loads for {drone}: mask 15, law course, hover 0.215 (what Gollum 0185 flew, the "
            "default since 2026-09-24; mask 4 / level / 0.236 before)",
            f"fc_mode {a.fc_mode} mask {a.override_mask} law {a.law} "
            f"hover {a.hover_throttle} guess {a.hover_throttle_is_guess} max {a.max_throttle}")
    except SystemExit as e:
        chk(False, f"autonomy.yaml loads for {drone}", repr(e))
    except Exception as e:
        chk(False, f"autonomy.yaml loads for {drone}", f"{type(e).__name__}: {e}")

# 1a'. the level law's parse-time guards --------------------------------------------------------
# (the circle's field-of-view guards, on Frodo's camera, went with the circle profile 2026-09-24)
LEVEL_PARSE = ["--config", "", "--law", "level"]   # the board's default is --law course since 2026-09-24


def parse_fails(argv):
    """True when parse_args refuses (argparse's error exits; it prints the reason to stderr)."""
    try:
        ss.parse_args(argv)
        return False
    except SystemExit:
        return True


chk(parse_fails(LEVEL_PARSE + ["--hover-alt", "2", "--fence-up", "1.5"]),
    "--fence-up under --hover-alt is refused (autonomy.yaml's 1.5 would land a 2 m climb on the way up)")
# the altitude profile: a yaml list or a comma string, every step inside (0.5 m, --fence-up - 0.1)
_hs = ss.parse_args(LEVEL_PARSE + ["--hover-alt-steps", "0.75,1.55", "--fence-up", "1.85"])
chk(_hs.hover_alt_steps == (0.75, 1.55) and _hs.hover_step_s == 20.0,
    "--hover-alt-steps 0.75,1.55 parses to the two steps, 20 s each", str(_hs.hover_alt_steps))
chk(ss.parse_args(LEVEL_PARSE).hover_alt_steps == (), "no --hover-alt-steps: the profile is empty, the hover constant")
chk(parse_fails(LEVEL_PARSE + ["--hover-alt-steps", "0.75,1.8", "--fence-up", "1.85"]),
    "--hover-alt-steps 1.8 under a 1.85 ceiling is refused (the climb to it would trip the ceiling rule)")
chk(parse_fails(LEVEL_PARSE + ["--hover-alt-steps", "0.5,1.5", "--fence-up", "1.85"]),
    "--hover-alt-steps 0.5 is refused (a step at the floor is a landing)")
chk(parse_fails(LEVEL_PARSE + ["--hover-alt-steps", "0.75,1.55", "--hover-step-s", "0"]),
    "--hover-step-s 0 is refused")

# 1a-2. the SPEED CAP: does it measure overspeed, or estimator noise? -------------------------
# Measured over every course run in flightlogs/gollum (2026-09-20): not one spent a
# MEASURABLE moment above 3.0 m/s -- p50 1.72-1.76 at a 1.8 cruise, p99 2.07-2.39, the
# fastest single sample ever recorded 2.91 (run 0134). Yet 0128 and 0134 both ended on
# this rule, because it fired on ONE sample and the old cap sat 3 % over that maximum.
_vc = ss.parse_args(["--config", "", "--law", "course", "--course-cruise", "1.8",
                     "--fc-mode", "angle", "--override-mask", "15", "--hover-alt", "0.6",
                     "--fence-up", "3", "--max-flight-s", "120"])


class _CapShim:
    def __init__(self, a):
        self.a, self._v_over_since = a, None
    v_cap = ss.StartSequence.v_cap
    v_cap_exceeded = ss.StartSequence.v_cap_exceeded


_sh = _CapShim(_vc)
chk(_sh.v_cap() >= 3.5, "v_cap: the course cap has real headroom over the cruise",
    f"cruise {_vc.course_cruise} -> cap {_sh.v_cap():.2f} ({_sh.v_cap() / _vc.course_cruise:.2f}x)")
chk(_sh.v_cap() > 2.91, "v_cap: above the fastest sample ever recorded (2.91 m/s, run 0134)",
    f"{_sh.v_cap():.2f} m/s")
# a spike shorter than --v-cap-s must NOT end the flight
_sh._v_over_since = None
chk(_sh.v_cap_exceeded(99.0, 100.0) is None, "v_cap: one sample over the cap does not land")
chk(_sh.v_cap_exceeded(99.0, 100.0 + 0.5 * _vc.v_cap_s) is None,
    "v_cap: still not, halfway through the window")
chk(_sh.v_cap_exceeded(0.5, 100.0 + 0.6 * _vc.v_cap_s) is None, "v_cap: dropping back clears it")
chk(_sh._v_over_since is None, "v_cap: and the latch is cleared, not left armed")
# a SUSTAINED overspeed must still end it
_sh._v_over_since = None
_sh.v_cap_exceeded(99.0, 200.0)
_over = _sh.v_cap_exceeded(99.0, 200.0 + _vc.v_cap_s + 0.01)
chk(_over is not None and _over[0] == 99.0 and _over[2] >= _vc.v_cap_s,
    "v_cap: a sustained overspeed still ends the flight", str(_over))
# the hover law keeps the absolute cap (no cruise to scale against)
_hv = _CapShim(ss.parse_args(["--config", "", "--law", "hover", "--fc-mode", "acro",
                              "--override-mask", "15", "--hover-throttle", "0.38",
                              "--hover-alt", "0.6", "--fence-up", "3"]))
chk(abs(_hv.v_cap() - _hv.a.v_cap) < 1e-9, "v_cap: the hover law keeps the absolute cap",
    f"{_hv.v_cap():.2f} m/s")

# 1a-3. the OTHER guards' margins, against what the flights actually did ----------------------
# Measured over every course run (2026-09-20), so a future change to any bar is a
# conscious one rather than a guess:
#
#   cross-track   bar 2.5 m    p50 1.13, p90 2.50, max 2.73 (0135)   margin 0.92x
#   tilt kill     bar  60 deg  p50 9.1,  p90 20.1, max 44.2 (0135)   margin 1.36x
#   fix gap       bar 3.0 s    p50 1.67, p90 3.28, max 3.94 (0135)
#
# The corridor is the one bar the flights actually sit ON, and it is single-sample like
# the speed cap was. That is DELIBERATE here and the code says why: "the estimate is what
# is doubted... a wrong-gate fix moves the estimate off the path and trips the corridor on
# the next tick". Landing is the conservative answer to not knowing where you are, and the
# net is only 3 m past the furthest gate. Left alone on purpose; this records the margin.
chk(_vc.course_corridor_m == 4.0,
    "corridor: 4 m, what Gollum 0185 flew (2026-09-22), the default since 2026-09-24 (2.5 through 0192, "
    "above every flown cross-track, worst 2.36 m)", f"{_vc.course_corridor_m} m")
chk(_vc.v_cap_s > 0 and _sh.v_cap() / _vc.course_cruise >= 1.8,
    "the speed cap, unlike the corridor, has BOTH headroom and persistence -- it fired on "
    "runs whose speed never left the envelope",
    f"{_sh.v_cap():.2f} m/s ({_sh.v_cap() / _vc.course_cruise:.2f}x), {_vc.v_cap_s} s")
# The vision-loss rule does not apply in COURSE, which is why five runs exceeded 3.0 s
# (3.06-3.94) and none landed for it -- COURSE_TEST called that "worth understanding".
chk("COURSE flies on" in open(os.path.join(HERE, "start_sequence.py"), encoding="utf-8").read(),
    "vision loss: COURSE flies on past --gate-lost-s, and the log line says so")

# 1b. the level law's altitude PID: anti-windup and limits -----------------------------------
import types
A = types.SimpleNamespace(hover_throttle=0.40, idle_throttle=0.06, max_throttle=0.55, thr_band=0.10,
                          thr_slew=0.30, alt_kp=0.08, alt_kd=0.05, alt_ki_level=0.03, alt_i_max=0.05,
                          alt_i_band_m=0.30, liftoff_m=0.15, fc_mode="angle")
law = ss.FlightLaw(A, (0.55, 0.75))
law.reset(0.36)
us = [law.throttle(0.75, 0.2, 0.0, 0.0, 0.02) for _ in range(1500)]         # 30 s stuck on the ground
chk(law.alt_i == 0.0 and not law.lifted, "stuck on the ground 30 s: the integrator never starts",
    f"alt_i {law.alt_i}")
chk(max(us) <= 0.50 + 1e-9, "stuck on the ground: throttle never above hover + band", f"max {max(us):.3f}")
law.reset(0.40)
law.throttle(0.75, 0.0, 0.20, 0.0, 0.02)                                     # lifted
for _ in range(3000):                                                        # 60 s, 0.25 m low, airborne
    law.throttle(0.75, 0.0, 0.50, 0.0, 0.02)
chk(abs(law.alt_i - 0.05) < 1e-9, "airborne and low for 60 s: the integrator stops at its clamp", f"{law.alt_i}")
law.reset(0.40)
law.throttle(0.75, 0.0, 0.20, 0.0, 0.02)
for _ in range(500):                                                         # 1 m low: outside the band
    law.throttle(1.5, 0.0, 0.5, 0.0, 0.02)
chk(law.alt_i == 0.0, "airborne 1 m low: no integration outside --alt-i-band-m", f"{law.alt_i}")
u = [law.throttle(0.0, 0.0, 2.0, 0.0, 0.02) for _ in range(500)]              # far too high
chk(min(u) >= 0.30 - 1e-9, "airborne and far too high: throttle floor at hover - band once lifted", f"min {min(u):.3f}")
law.reset(0.40)
law.throttle(0.75, 0.0, 0.20, 0.0, 0.02)
for _ in range(300):
    law.throttle(0.75, 0.0, 0.60, 0.0, 0.02, integrate=False)
chk(law.alt_i == 0.0, "integrate=False (LAND) freezes the integrator")
bf = ss.BaroFilter(0.4, 0.05)
import random
rnd = random.Random(1)
est = [bf.update(0.3 * (k * 0.1) + rnd.gauss(0, 0.03), k * 0.1) for k in range(100)]   # 0.3 m/s climb, 3 cm noise
chk(abs(est[-1][1] - 0.3) < 0.1, "baro filter: climb rate from a noisy 10 Hz ramp", f"vz {est[-1][1]:.2f}")

# 2. scenarios ----------------------------------------------------------------------------
# The script's own options, taken off the command line here; what is left names scenarios.
_FLAGS = ("--virtual-clock", "--native-fc", "--native-est", "--native-ctl", "--native-log", "--native-seq")
OPTS = {x for x in sys.argv[1:] if x in _FLAGS}
sys.argv[1:] = [x for x in sys.argv[1:] if x not in _FLAGS]
# --virtual-clock: every scenario flown by tools/replay/run.py on the virtual clock (the
# harness the regression baseline is made with), so these assertions judge the harness too
VIRTUAL = "--virtual-clock" in OPTS
tmp = tempfile.mkdtemp(prefix="start_sequence_test_")
FAST = ["--hover-alt", "0.6", "--climb-mps", "0.3", "--descent-mps", "0.3",
        "--hover-s", "4",    # was 1: Gollum's takeoff overshoots a 0.6 m hover by 0.15-0.2 m and has not come back after 1 s
                             # (settled half 0.74-0.80 m); after 4 s it is at 0.66-0.67 (2026-11-22). At the course's 1.39 m hover
                             # the overshoot is 0.05-0.07 m (Gazebo SITL, 2026-11-21)
        "--preflight-every-s", "0.2", "--config", "", "--mask-check", "dump",
        "--native", "off",   # the board default is `both` since 2026-09-21 pm; the C++ is not built on a laptop
        "--native-cuda", "allow",   # the default is `require` since 2026-09-24 (0185), refused at parse with --native off
        "--cells", "4",      # the default is 6 since 2026-09-24 (0185); the fake FC's 16.4 V pack as 6S is 2.73 V/cell, refused
        "--min-free-gb", "0.5",   # the board's logging floor is 2 GB; this laptop's drive C: sits at 1.5-1.9 GB free (2026-09-24),
                                  # and under the floor PREFLIGHT never goes READY, so every fake flight ran to its timeout
        "--drone", "gollum",   # a run names its drone (drone_identity.py): no ~/.drone_name off the board, and none is guessed
        "--console", "all"]  # the checks below read PASS lines off stdout; the board default is `problems`
                             # since 2026-09-22 (the console_* scenarios are the ones that exercise it)
# --native-fc: every scenario with the FC link in C++ (--native-fc on; native/build.sh fc_link),
# on either clock: these assertions judge the C++ link's poller, stream and stall guard too
# They go LAST on every command line (TAIL), after the scenario's own options (argparse: the last wins).
TAIL = []
if "--native-fc" in OPTS:
    TAIL += ["--native-fc", "on"]
# --native-est: the estimator's stage-2 C++ (--native-est on, over the C++ filter: --native eskf;
# native/build.sh eskf), its own thread included -- on the wall clock, the one place that thread runs for real
if "--native-est" in OPTS:
    TAIL += ["--native", "eskf", "--native-est", "on"]
# --native-ctl: the control laws in C++ (--native-ctl on; native/build.sh control): the level,
# course, hover and gate-hold laws the scenarios fly
if "--native-ctl" in OPTS:
    TAIL += ["--native-ctl", "on"]
# --native-log: the logging in C++ (--native-log on; native/build.sh logging): the pre-roll ring,
# the .aigplog sink, the run directory, events.txt -- every file the checks below read
if "--native-log" in OPTS:
    TAIL += ["--native-log", "on"]
# --native-seq: the sequencer in C++ (--native-seq on): the phase machine and the watchdogs
if "--native-seq" in OPTS:
    TAIL += ["--native-seq", "on"]
# The sequence on the level law with the fake map: the pre-course behaviour every scenario that is
# not about the course used to get from the defaults (--law level, no gate source) until 2026-09-24.
# --gate-map has no off switch and refuses --gate-source none, so the fake map is the least a
# laptop flight can carry now.
LEVEL = ["--law", "level", "--gate-source", "fake"]

# --course-lost hold: the sweep is a triangle wave about the heading at the loss, +-span at
# rate, starting toward `dir`. Checked here by the numbers rather than only through a flight.
_h = type("H", (), {})()
_h.a = type("A", (), {"course_lost_yaw_span_deg": 90.0, "course_lost_yaw_dps": 15.0})()
_h._hold = {"t0": 100.0, "yaw0": 0.5, "dir": -1.0}
_y = [ss.StartSequence._hold_yaw(_h, 100.0 + t) for t in (0.0, 2.0, 6.0, 12.0, 18.0, 24.0, 30.0)]
_want = [0.5, 0.5 - math.radians(30), 0.5 - math.radians(90), 0.5, 0.5 + math.radians(90), 0.5, 0.5 - math.radians(90)]
chk(all(abs(hc.wrap_pi(y - w)) < 1e-9 for y, w in zip(_y, _want)),
    "hold sweep: 15 deg/s toward dir, reverses at -90 (6 s) and +90 (18 s), back through yaw0 at 12 and 24 s",
    str([round(math.degrees(y - 0.5), 1) for y in _y]))
_h.a.course_lost_yaw_span_deg = 0.0
chk(ss.StartSequence._hold_yaw(_h, 137.0) == 0.5, "hold sweep: span 0 holds the heading")
have_x264 = False
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
    have_x264 = Gst.ElementFactory.find("x264enc") is not None
except Exception:
    pass

SCENARIOS = {
    "normal": LEVEL + ["--fake-pilot", "normal", "--camera", "off"],
    "dry": LEVEL + ["--fake-pilot", "normal", "--dry-run", "--camera", "off"],
    "handback": LEVEL + ["--fake-pilot", "handback", "--camera", "off"],
    "disarm_mid": LEVEL + ["--fake-pilot", "disarm_mid", "--camera", "off"],
    "override_first": LEVEL + ["--fake-pilot", "override_first", "--camera", "off"],
    "manual": LEVEL + ["--fake-pilot", "manual", "--camera", "off"],
    "arm_early": LEVEL + ["--fake-pilot", "arm_early", "--camera", "off"],
    "handback_reengage": LEVEL + ["--fake-pilot", "handback_reengage", "--camera", "off"],
    "armed_at_start": LEVEL + ["--fake-pilot", "armed_at_start", "--camera", "off"],
    "tilt": LEVEL + ["--fake-pilot", "normal", "--fake-tilt-s", "6", "--camera", "off"],
    "bad_mask": LEVEL + ["--fake-pilot", "normal", "--fake-mask", "20", "--max-session-s", "12", "--camera", "off"],
    "guess_low": LEVEL + ["--fake-pilot", "normal", "--fake-hover-throttle", "0.42", "--hover-s", "15", "--camera", "off"],
    "angle_override": LEVEL + ["--fake-pilot", "normal", "--fake-angle", "override", "--camera", "off"],
    # the hover law (the takeoff and hover of every run, hover_controller.py) in ACRO, on the fake map
    "hover_law": ["--fake-pilot", "normal", "--law", "hover", "--gate-source", "fake", "--fc-mode", "acro",
                  "--hover-throttle", "0.38", "--override-mask", "15", "--camera", "off"],
    "two_flights": LEVEL + ["--fake-pilot", "normal", "--dry-run", "--service", "--max-flights", "2", "--camera", "off"],
    # the map: every opening in view matched and fused (flight_client/map_fusion), from engage on the pad
    "gate_map": LEVEL + ["--fake-pilot", "normal", "--gate-map", "--camera", "off"],
    # the course in ANGLE (METHOD 6.5): the tracker's attitude demand as tilt sticks. The fake has no
    # lateral dynamics, so the IMU-only estimate leaves the path: the corridor (or the timeout) lands it.
    # (--gate-source fake since 2026-09-24: the default is the camera, refused with --fake; the map is on)
    "course_angle": ["--fake-pilot", "normal", "--law", "course", "--gate-source", "fake", "--fc-mode", "angle",
                     "--hover-throttle", "0.38",
                     "--override-mask", "15", "--camera", "off", "--fence-xy", "30", "--fence-up", "6",
                     "--max-flight-s", "400", "--course-stop-after-gate", "gate_2", "--course-timeout-s", "15"],
    # gates 1 and 2 as the first course flight flies them (2026-09-18): the full map fusion (not
    # deweighted), the stop 2 m past gate 2, the yaw handoff, the fence the path's own box, the
    # hover throttle scaled to the battery (the fake reads 16.4 V; 16.0 is the reference here)
    "course_gates12": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                       "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                       "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                       "--course-yaw", "handoff", "--course-timeout-s", "15", "--hover-v-ref", "16.0"],
    # --course-lost hold (2026-09-22): the fake map source goes blind 3-11 s into COURSE. The
    # hold must begin 3 s into the outage, hover on the estimate, sweep the camera, resume
    # within a second of the sightings returning and still reach the stop. Span 30 here so the
    # fake's +-35 deg field still holds a gate when the outage ends (the +-90 geometry is checked
    # by the numbers above).
    "course_hold": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                    "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                    "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_2",
                    "--course-yaw", "handoff", "--course-timeout-s", "60", "--hover-v-ref", "16.0",
                    "--course-lost", "hold", "--course-lost-yaw-span-deg", "30", "--fake-vision-drop", "3:11",
                    # the attempt file's guards: blind, the fake's estimate drifts ~0.7 m/s and the fixes'
                    # return jumps it back -- the 1.5 m fence and the 2.5 m corridor both landed this
                    # flight before the hold could be seen
                    "--course-corridor-m", "6", "--fence-margin-m", "3"],
    # the same outage never ending: the hold lands after --course-lost-max-s
    "course_hold_land": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                         "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                         "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_2",
                         "--course-yaw", "handoff", "--course-timeout-s", "60", "--hover-v-ref", "16.0",
                         "--course-lost", "hold", "--course-lost-max-s", "5", "--fake-vision-drop", "3:90",
                         # the fake's blind estimate wanders ~1 m/s (no horizontal physics), so the fence
                         # is pushed out of the way here to see the hold's OWN landing fire
                         "--course-corridor-m", "60", "--fence-margin-m", "30"],
    # the flown behaviour under the same outage: no hold, the course flies on (fly_on is the default)
    "course_fly_on": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                      "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                      "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_2",
                      "--course-yaw", "handoff", "--course-timeout-s", "60", "--hover-v-ref", "16.0",
                      "--fake-vision-drop", "3:11", "--course-corridor-m", "6", "--fence-margin-m", "3"],
    # --console problems (the board default since 2026-09-22): no PASS check on stdout, all of
    # them in events.txt; and with a check failing, that FAIL is on stdout
    "console_quiet": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                      "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                      "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                      "--course-yaw", "handoff", "--course-timeout-s", "15", "--hover-v-ref", "16.0",
                      "--console", "problems"],
    "console_fail": LEVEL + ["--fake-pilot", "normal", "--fake-mask", "20", "--max-session-s", "12", "--camera", "off",
                             "--console", "problems"],
    # --- the 2026-09-22 trace fixes ---
    # override off on the pad (RAMP), then on: idle streamed, SETTLE, never a landing from hover throttle
    "handback_pad": ["--fake-pilot", "handback_pad", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                     "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                     "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff", "--hover-v-ref", "16.0",
                     "--course-stop-after-gate", "gate_1", "--course-timeout-s", "15"],
    # a lost track in COURSE lands after --course-lost-land-s (fly_on; the fake goes blind 3 s in)
    "course_lost_land": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                     "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                     "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff", "--hover-v-ref", "16.0",
                         "--course-stop-after-gate", "gate_2", "--course-timeout-s", "60",
                         "--course-lost-land-s", "5", "--fake-vision-drop", "3:90",
                         "--course-corridor-m", "60", "--fence-margin-m", "30"],
    # 2026-11-18 (owner): lost fixes do not land by default (--course-lost-land-s 0): blind 3 s in for 90 s,
    # the course flies on the estimate with a loud rate-limited ERROR until its own timer
    "course_lost_no_land": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                            "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                            "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff", "--hover-v-ref", "16.0",
                            "--course-stop-after-gate", "gate_2", "--course-timeout-s", "40",
                            "--fake-vision-drop", "3:90", "--course-corridor-m", "60", "--fence-margin-m", "30"],
    # the course law raising: the exception net lands on the hover law, the process lives
    "course_law_raises": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                     "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                     "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff", "--hover-v-ref", "16.0",
                          "--course-stop-after-gate", "gate_2", "--course-timeout-s", "60",
                          "--fake-course-raise-s", "3"],
    # --cells pinned: the fake's 16.4 V pack as 4S passes (4.10 V/cell) and says so; as 6S it is refused
    "cells_pinned_ok": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                     "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                     "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff", "--hover-v-ref", "16.0",
                        "--course-stop-after-gate", "gate_1", "--course-timeout-s", "15", "--cells", "4"],
    "cells_pinned_refuse": LEVEL + ["--fake-pilot", "normal", "--camera", "off", "--cells", "6", "--max-session-s", "12"],
    # --native-cuda require with the laptop's --native off: refused at parse time, nothing opened
    "cuda_require_refused": LEVEL + ["--fake-pilot", "normal", "--camera", "off", "--native-cuda", "require"],
    # override off in HOVER then on again, on the course profile: the landing anchors where the drone is
    "handback_reengage_course": ["--fake-pilot", "handback_reengage", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                                 "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                                 "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-yaw", "handoff", "--hover-v-ref", "16.0",
                                 "--course-stop-after-gate", "gate_1", "--course-timeout-s", "15", "--hover-s", "4"],
    # (course_plan, `--course-yaw plan`, went 2026-09-24: pq1_yaw_plan.json is not in this repository;
    #  `handoff` flew 0185 and is what every course scenario here flies.)
    # the start-pose check (2026-09-18): the pose gate 1 gives on the pad against the limits. A
    # negative limit fails any pose: refused on the pad, never airborne; then the CLI override
    "start_pose_refused": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                           "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                           "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                           "--course-timeout-s", "10", "--start-max-d-m", "-1"],
    "start_pose_override": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                            "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                            "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                            "--course-timeout-s", "10", "--start-max-d-m", "-1", "--no-start-pose-check"],
    # the camera pitch measured on the pad (METHOD 5.4, 2026-09-19): the ramp holds the idle
    # until gate 1 has given it, then flies on the re-tilted sightings; a bound no tilt meets refuses.
    # The fake sees the map from the body origin on the floor, so its "lens" is the lever arm's
    # point 0.013 m below it (--pad-camera-height -0.013), and its 1 % PnP noise spreads the pad
    # frames ~0.5 deg (0.02-0.12 on the board's runs): the spread bound is 1 deg here. Only the
    # plumbing up to the takeoff is checked: the fake sees from the ESTIMATE, so any correction
    # (its noise measures ~0.2 deg) is a bias the filter chases every frame and the fake course
    # wanders off; on the board the sightings come from the world
    "pad_pitch": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                  "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                  "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                  "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height", "-0.013",
                  "--pad-pitch-iqr-deg", "1"],
    "pad_pitch_refused": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                          "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                          "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                          "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height", "-0.013",
                          "--pad-pitch-iqr-deg", "1", "--pad-pitch-max-deg", "0.001"],
    # --pad-pitch-mount-deg (2026-10-14): the window is about the mount's own tilt. The fake's file
    # tilt is -3.0 and it measures -2.8, so +-1 deg about a -2 mount passes where the flown absolute
    # +-1 would refuse (|-2.8| > 1), and a 25 deg mount (the racing line's) refuses a level camera,
    # naming the mount
    "pad_pitch_mount": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                        "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                        "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                        "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height", "-0.013",
                        "--pad-pitch-iqr-deg", "1", "--pad-pitch-max-deg", "1", "--pad-pitch-mount-deg", "-2"],
    "pad_pitch_mount_refused": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle",
                                "0.38", "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                                "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                                "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height", "-0.013",
                                "--pad-pitch-iqr-deg", "1", "--pad-pitch-mount-deg", "25"],
    # ...and the same in the Python fusion (start_sequence.pad_pitch_frame), not the C++ FusionHost
    "pad_pitch_mount_refused_py": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle",
                                   "0.38", "--override-mask", "15", "--camera", "off", "--gate-source", "fake",
                                   "--gate-map", "--gate-map-tau-c", "0", "--max-flight-s", "120",
                                   "--course-stop-after-gate", "gate_1", "--course-timeout-s", "10", "--camera-pitch",
                                   "pad", "--pad-camera-height", "-0.013", "--pad-pitch-iqr-deg", "1",
                                   "--pad-pitch-mount-deg", "25", "--native", "off"],
    # --camera-tilt-planned-deg (2026-11-21): the pad's tilt against the one the heading table was planned for, half a table step
    # (--pad-tilt-tol-deg, 2.5) either way. The fake's camera measures about -2: planned 0 with tol 3 passes; planned 5 is 7 off
    # (inside the absolute 10 bar) and is refused naming both tilts and the 0 deg table. The same in the C++ FusionHost: test_seq_native.py
    "pad_tilt_planned": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                       "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                       "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                       "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height", "-0.013",
                       "--pad-pitch-iqr-deg", "1", "--camera-tilt-planned-deg", "0", "--pad-tilt-tol-deg", "3", "--native", "off"],
    "pad_tilt_planned_refused": ["--fake-pilot", "normal", "--law", "course", "--fc-mode", "angle", "--hover-throttle", "0.38",
                       "--override-mask", "15", "--camera", "off", "--gate-source", "fake", "--gate-map",
                       "--gate-map-tau-c", "0", "--max-flight-s", "120", "--course-stop-after-gate", "gate_1",
                       "--course-timeout-s", "10", "--camera-pitch", "pad", "--pad-camera-height", "-0.013",
                       "--pad-pitch-iqr-deg", "1", "--camera-tilt-planned-deg", "5", "--native", "off"],
    # ---- the fake flight of THE PROFILE (2026-09-20, docs/PLAN_RUN_LAUNCHER.md I6; the five other
    # profiles' flights went with their yamls 2026-09-24). Not a re-test of the laws above: what
    # this exercises is that the profile start_sequence.py flies (runs/course_0185.yaml since 2026-11-11: runs/course.yaml
    # is se3, which only the ROS 2 graph flies), resolved through --profile,
    # actually FLIES -- it parses, PREFLIGHT passes, the sequence engages, climbs and lands, and
    # meta.json names the file every value came from.
    #
    # The overrides on it are the laptop, not the run: --gate-source fake (the profile says
    # `camera`, which parse_args refuses with --fake), --native off and --native-cuda allow (the
    # C++ and its CUDA stage are built on the board), --hover-throttle 0.38 with --hover-v-ref 16.0
    # (the toy plant's, at the fake FC's 16 V; FAST passes --config "" so autonomy.yaml is not
    # read), --cells 4 (the fake's 4S pack). FAST's --hover-alt 0.6 / --hover-s 1 apply as they do
    # to every other scenario, so the heights and the hold times here are the test's, not the
    # profile's; --course-timeout-s 15 ends the fake's wander.
    "profile_course": ["--profile", "course_0185", "--fake-pilot", "normal", "--camera", "off",
                       "--gate-source", "fake", "--native", "off", "--hover-throttle", "0.38",
                       "--hover-v-ref", "16.0", "--course-timeout-s", "15"],
    # the altitude profile (hover_pack.yaml): the hover law in ANGLE stepping 0.9 <-> 0.55 m with
    # 1.5 s dwells at FAST's 0.3 m/s, from the 0.6 m takeoff. In 10 s of HOVER: 1.5 s at 0.6, up
    # to 0.9 (1.0 s), 1.5 s, down to 0.55 (1.17 s), 1.5 s, up (1.17 s), 1.5 s, down (1.17 s,
    # arriving at 10.5 s) -- four moves, the fifth would start at 12 s, after the landing
    "hover_steps": ["--fake-pilot", "normal", "--law", "hover", "--gate-source", "fake", "--fc-mode", "angle",
                    "--hover-throttle", "0.38", "--override-mask", "15", "--camera", "off",
                    "--hover-alt-steps", "0.9,0.55", "--hover-step-s", "1.5", "--hover-s", "10", "--fence-up", "1.2"],
}
# What each profile must be seen to have asked for, in the run's own meta.json: the values,
# and that config_provenance names the FILE rather than saying `cli` as a launcher-flattened
# yaml did. Spelled out per profile so a silent edit to runs/*.yaml reads as a regression.
PROFILE_SAYS = {
    # 1.5 m/s since 2026-09-21 pm (Frodo 0192); kx 4 / kv 2.5, slew 25, corridor 4 and max_session 1500 are what
    # Gollum 0185 flew (2026-09-22), in the profile and the board's own defaults since 2026-09-24
    "profile_course": ("course_0185", {"law": "course", "gate_map": True, "course_cruise": 1.5, "course_kx_xy": 4.0,
                                  "course_kv_xy": 2.5, "course_att_slew_dps": 25.0, "course_corridor_m": 4.0,
                                  "max_session_s": 1500.0, "native_cuda": "require"}),
}
if have_x264 and not VIRTUAL:     # GStreamer runs on the wall clock: not on the virtual one
    SCENARIOS["camera"] = LEVEL + ["--fake-pilot", "normal", "--dry-run", "--camera", "test"]


START = ([os.path.join(os.path.dirname(HERE), "tools", "replay", "run.py"), "argv", "--"] if VIRTUAL
         else [os.path.join(HERE, "start_sequence.py")])


def run(name):
    d = os.path.join(tmp, name)
    cmd = [sys.executable] + START + ["--fake", "--runs-dir", d] + FAST + SCENARIOS[name] + TAIL
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=150, stdin=subprocess.DEVNULL)
    runs = sorted(glob.glob(os.path.join(d, "[0-9][0-9][0-9][0-9]_*")))
    return name, p, runs


def meta(run_dir):
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        return json.load(f)


def phases(run_dir):
    return [r["values"][0] for r in iter_records(os.path.join(run_dir, "flight.aigplog"))
            if r["type"] == "data" and r["topic"] == "cmd"]


def cmds(run_dir):
    return [dict(zip(r["fields"], r["values"])) for r in iter_records(os.path.join(run_dir, "flight.aigplog"))
            if r["type"] == "data" and r["topic"] == "cmd"]


if sys.argv[1:]:
    # a subset by name: ~30 fake flights in parallel is timing-sensitive on a laptop
    unknown = [n for n in sys.argv[1:] if n not in SCENARIOS]
    if unknown:
        sys.exit(f"unknown scenario(s) {unknown}; have {sorted(SCENARIOS)}")
    SCENARIOS = {n: SCENARIOS[n] for n in sys.argv[1:]}

with concurrent.futures.ThreadPoolExecutor(len(SCENARIOS)) as pool:
    results = {name: (p, runs) for name, p, runs in pool.map(run, SCENARIOS)}


def topic(run_dir, name):
    return [dict(zip(r["fields"], r["values"]), t=r["timestamp_ns"] / 1e9)
            for r in iter_records(os.path.join(run_dir, "flight.aigplog"))
            if r["type"] == "data" and r["topic"] == name]

for name in SCENARIOS:
    p, runs = results[name]
    out = p.stdout
    print(f"--- {name}: exit {p.returncode}, {len(runs)} run(s)")
    if (p.returncode not in (0, 1) and name != "cuda_require_refused") or "Traceback" in p.stderr:
        print(p.stdout[-3000:], p.stderr[-3000:])

    if name in ("normal", "dry", "tilt", "armed_at_start", "camera", "hover_law", "guess_low", "angle_override",
                "arm_early", "gate_map", "course_angle", "course_gates12", "hover_steps") or name in PROFILE_SAYS:
        chk(p.returncode == 0 and len(runs) == 1 and runs[0].endswith("_auto"), f"{name}: one _auto run, exit 0")
        if runs:
            m, c = meta(runs[0]), cmds(runs[0])
            ph = [x["phase"] for x in c]
            chk(m["engaged"] and not m["handback"] and not m["killed"], f"{name}: engaged, no handback, not killed")
            need = ("ARMED_IDLE", "RAMP", "TAKEOFF", "HOVER", "LAND", "SETTLE", "WAIT_DISARM")
            chk(all(x in ph for x in need) and (name == "arm_early" or "WAIT_ARM" in ph),
                f"{name}: every phase logged", str(sorted(set(ph))))
            chk(m["end_reason"] == "pilot disarmed in WAIT_DISARM", f"{name}: ended by the pilot's disarm", m["end_reason"])
            chk(m["log"]["dropped_records"] == {} and m["log"]["writer_error"] is None, f"{name}: log complete")
            # I8: the run must record WHERE each setting came from and what the
            # environment was, or a flight cannot be told apart from one whose yaml
            # said something else. DET_V2_PIPELINE=1 was ignored on four real runs
            # with nothing in the record but a warn line.
            prov, env = m.get("config_provenance") or {}, m.get("params_snapshot") or {}
            chk(len(prov) > 100 and set(prov) <= set(m["args"]) | {"drone", "config"},
                f"{name}: every setting has a provenance", f"{len(prov)} entries")
            chk(set(prov.values()) <= {"cli", "default", "yaml:defaults"} |
                {v for v in prov.values() if v.startswith(("yaml:drones.", "--control ", "derived:", "runs/"))},
                f"{name}: provenance values are sources, not junk",
                str(sorted(set(prov.values()))[:4]))
            want_law = ("cli" if "--law" in SCENARIOS[name] else
                        f"runs/{PROFILE_SAYS[name][0]}.yaml" if name in PROFILE_SAYS else "default")
            chk(prov.get("law") == want_law,
                f"{name}: --law's provenance matches how it was actually set",
                f"{prov.get('law')!r} (want {want_law!r})")
            chk(len(env) >= 160 and all(isinstance(v, dict) and "value" in v and "source" in v for v in env.values()),
                f"{name}: every parameter, with its value and its source, is in the record (params_snapshot)",
                f"{len(env)} params")
            if name in PROFILE_SAYS:
                prof, want = PROFILE_SAYS[name]
                chk(m["args"].get("profile_used") == f"runs/{prof}.yaml",
                    f"{name}: the run records which profile it flew",
                    str(m["args"].get("profile_used")))
                # native_cuda: the profile's `require` is what the board flies; the laptop types
                # `allow` (FAST) and the record must say the cli outranked the file
                flown = {k: v for k, v in want.items() if k != "native_cuda"}
                bad = {k: (v, m["args"].get(k)) for k, v in flown.items() if m["args"].get(k) != v}
                chk(not bad, f"{name}: runs/{prof}.yaml's own values reached the flight",
                    "; ".join(f"{k}: want {a!r}, flew {b!r}" for k, (a, b) in bad.items()))
                src = {k: prov.get(k) for k in flown}
                chk(all(v == f"runs/{prof}.yaml" for v in src.values()),
                    f"{name}: and the record names the FILE, not `cli`", str(src))
                chk(m["args"].get("native_cuda") == "allow" and prov.get("native_cuda") == "cli",
                    f"{name}: the laptop's --native-cuda allow outranks the profile's require, and the record says cli",
                    f"{m['args'].get('native_cuda')!r} from {prov.get('native_cuda')!r}")
            eng = [x for x in c if x["phase"] in ("TAKEOFF", "HOVER", "LAND", "SETTLE")]
            drops = [eng[i]["throttle"] - eng[i + 1]["throttle"] for i in range(len(eng) - 1)]
            chk(not drops or max(drops) < 0.05, f"{name}: no throttle cut while engaged (largest drop per tick)",
                f"{max(drops) if drops else 0:.3f}")
            pre = [x for x in c if x["armed"] != 1]
            chk(len(pre) > 0, f"{name}: pre-roll before the arm is in the run")
            ev = open(os.path.join(runs[0], "events.txt"), encoding="utf-8").read()
            chk("verdict_at_arm PASS override mask and switches" in ev, f"{name}: the verdict is in events.txt")
            idle = m["args"]["idle_throttle"]
            top = max(x["throttle"] for x in c)
            if "--dry-run" in SCENARIOS[name]:
                chk(top <= idle + 1e-9, f"{name}: throttle never above idle", f"max {top}")
            else:
                chk(top > idle + 0.1, f"{name}: the hover raised the throttle", f"max {top}")
                hov = [x for x in c if x["phase"] == "HOVER"]
                hov = hov[len(hov) // 2:]                  # settled half: the integrator has had time
                # the RUN's own reference, not a literal 0.6: FAST pins 0.6 for every scenario
                # that does not name its own, and a profile whose geometry needs height (the
                # circle) does name one. The label is unchanged for every scenario at 0.6.
                # hover_steps moves its reference (z_ref_up) through the hover, so it is held
                # to the mean of what the ticks carried instead.
                want_alt = float(m["args"]["hover_alt"])
                if name == "hover_steps":
                    want_alt = sum(x["z_ref_up"] for x in hov) / len(hov) if hov else float("nan")
                hov = [x["z_up"] for x in hov]
                chk(hov and abs(sum(hov) / len(hov) - want_alt) < 0.15,
                    f"{name}: hovered near {want_alt:g} m",
                    f"{sum(hov) / len(hov):.2f}" if hov else "no hover")
    if name == "course_angle" and runs:
        ph = phases(runs[0])
        chk("COURSE" in ph and ph.index("COURSE") > ph.index("HOVER") and ph.index("LAND") > ph.index("COURSE"),
            "course_angle: HOVER -> COURSE -> LAND")
        chk("off the path" in out or "course not complete" in out or "outside the fence box" in out,
            "course_angle: landed by the corridor, the fence box (the path's, since 2026-09-18) or the timeout")
        crs = [dict(zip(r["fields"], r["values"])) for r in iter_records(os.path.join(runs[0], "flight.aigplog"))
               if r["type"] == "data" and r["topic"] == "course"]
        chk(len(crs) > 100 and max(abs(x["roll_des"]) for x in crs) <= 15.01,
            "course_angle: the course topic is logged, the attitude demand within the tilt clamp", f"{len(crs)} records")
    if name == "course_gates12" and runs:
        chk(any("start_pose" in ln and "OK: gate 1 at" in ln for ln in out.splitlines()),
            "course_gates12: the start pose from gate 1 passes the check")
        ph = phases(runs[0])
        chk("COURSE" in ph and ph.index("COURSE") > ph.index("HOVER") and "LAND" in ph,
            "course_gates12: HOVER -> COURSE -> LAND")
        # +- 3 m: what Gollum 0185 flew (fence_margin_m 3, the default since 2026-09-24; 1.5 through 0192 gave
        # N -2.0..20.4, E -1.5..4.6). The 3 m margin reaches further back than the 2 m behind the start
        chk("PASS geofence: the course's box: N -3.0..21.9 m, E -3.0..6.1 m, 2.39 m up" in out,
            "course_gates12: the fence is the path's box to 2 m past gate 2 +- 3 m (0185's margin), 1 m above it",
            (out.split("geofence:")[1][:120] if "geofence:" in out else "no geofence line"))
        chk("yaw_gate" in out and "the nose on gate 1 (crossing 0)" in out,
            "course_gates12: the yaw handoff runs, the nose on gate 1 first")
        c = cmds(runs[0])
        crs_cmd = [x for x in c if x["phase"] == "COURSE"]
        want = 0.38 * 16.0 / 16.4
        chk(crs_cmd and all(abs(x["u_hover"] - want) < 1e-3 for x in crs_cmd) and abs(crs_cmd[-1]["v_bat"] - 16.4) < 0.05,
            "course_gates12: the hover throttle follows the battery in flight (0.38 x 16.0 / 16.4)",
            f"u_hover {crs_cmd[-1]['u_hover']:.4f} at {crs_cmd[-1]['v_bat']:.2f} V" if crs_cmd else "no COURSE ticks")
        pre = [x for x in c if x["phase"] in ("ARMED_IDLE", "RAMP")]
        chk(pre and all(abs(x["u_hover"] - 0.38) < 1e-9 for x in pre),
            "course_gates12: on the pad (unloaded) the reference hover throttle, not the battery's")
        crs = [dict(zip(r["fields"], r["values"])) for r in iter_records(os.path.join(runs[0], "flight.aigplog"))
               if r["type"] == "data" and r["topic"] == "course"]
        chk(len(crs) > 100 and max(max(abs(x["roll_des"]), abs(x["pitch_des"])) for x in crs) <= 10.01,
            "course_gates12: the attitude demand within the 10 deg clamp",
            f"max {max(max(abs(x['roll_des']), abs(x['pitch_des'])) for x in crs):.2f} deg" if crs else "no course topic")
    if name in ("start_pose_refused", "start_pose_override"):
        chk(p.returncode == 0 and len(runs) == 1, f"{name}: one run, exit 0")
        ph = phases(runs[0]) if runs else []
        if name == "start_pose_refused":
            chk("#####  START POSE CHECK FAILED -- NOT TAKING OFF" in out and "OUT OF LIMITS: D" in out,
                "start_pose_refused: the all-caps banner names the failed check")
            chk("TAKEOFF" not in ph and "SETTLE" in ph and "START POSE CHECK FAILED, NOT TAKING OFF" in out,
                "start_pose_refused: refused on the pad, never TAKEOFF", str(sorted(set(ph))))
            if runs:
                m, c = meta(runs[0]), cmds(runs[0])
                chk(max(x["throttle"] for x in c) <= m["args"]["liftoff_throttle"] + 1e-6
                    and m["end_reason"] == "pilot disarmed in WAIT_DISARM",
                    "start_pose_refused: the throttle never past the ramp's top; the pilot disarms",
                    f"max {max(x['throttle'] for x in c):.3f}, {m['end_reason']}")
        else:
            chk("CHECK OVERRIDDEN (--no-start-pose-check): FLYING ANYWAY" in out and "TAKEOFF" in ph,
                "start_pose_override: --no-start-pose-check flies anyway, with the all-caps warning", str(sorted(set(ph))))
    if name in ("pad_pitch", "pad_pitch_refused"):
        chk(p.returncode == 0 and len(runs) == 1, f"{name}: one run, exit 0")
        ph = phases(runs[0]) if runs else []
        m = meta(runs[0]) if runs else {}
        pp = m.get("camera_pitch") or {}
        chk(pp.get("n") == 15 and abs(pp.get("tilt_deg", 99) - pp.get("file_deg", 0) - pp.get("delta_deg", 0)) < 1e-9,
            f"{name}: the pitch measured on 15 frames of gate 1, in meta.json", str(pp))
        if name == "pad_pitch":
            chk("camera_pitch   OK:" in out and "start_pose     OK:" in out and "TAKEOFF" in ph
                and out.index("camera_pitch   OK:") < out.index("map_init"),
                "pad_pitch: measured before the start pose, which passes, then TAKEOFF", str(sorted(set(ph))))
            c = cmds(runs[0]) if runs else []
            ramp = [x for x in c if x["phase"] == "RAMP"]
            chk(ramp and ramp[0]["throttle"] <= m["args"]["idle_throttle"] + 1e-9,
                "pad_pitch: the ramp starts at the idle, held for the measurement")
        else:
            chk("#####  CAMERA PITCH CHECK FAILED -- NOT TAKING OFF" in out and "THE MOUNT HAS FLOPPED" in out,
                "pad_pitch_refused: the all-caps banner names the failed check")
            chk("TAKEOFF" not in ph and "START POSE CHECK FAILED, NOT TAKING OFF" in out,
                "pad_pitch_refused: refused on the pad, never TAKEOFF", str(sorted(set(ph))))
    if name in ("pad_pitch_mount", "pad_pitch_mount_refused", "pad_pitch_mount_refused_py"):
        ph = phases(runs[0]) if runs else []
        pp = (meta(runs[0]) if runs else {}).get("camera_pitch") or {}
        tilt = pp.get("tilt_deg", 99.0)
        if name == "pad_pitch_mount":
            chk(abs(tilt + 2.0) <= 1.0 < abs(tilt) and "camera_pitch   OK:" in out and "TAKEOFF" in ph,
                "pad_pitch_mount: the tilt (the file's -3.0 here, -2.8 measured) is inside +-1 about the -2 mount and "
                "outside the absolute +-1 that would refuse it: TAKEOFF",
                f"tilt {tilt:+.2f}, phases {sorted(set(ph))}")
        else:
            chk(abs(tilt + 2.8) < 1.0 and "ABOUT THE MOUNT'S +25): THE MOUNT HAS FLOPPED" in out and "TAKEOFF" not in ph,
                "pad_pitch_mount_refused: a level camera on a 25 deg mount is 27 deg off it: refused, naming the mount",
                f"tilt {tilt:+.2f}, phases {sorted(set(ph))}")
    if name in ("pad_tilt_planned", "pad_tilt_planned_refused"):
        ph = phases(runs[0]) if runs else []
        if name == "pad_tilt_planned":
            chk("camera_pitch   OK:" in out and "TAKEOFF" in ph,
                "pad_tilt_planned: measured about -2 against a planned 0 (tolerance 3): TAKEOFF", str(sorted(set(ph))))
        else:
            chk("DEG MEASURED ON THE PAD, THE RUN IS PLANNED FOR +5.0 (LIMIT +-2.5)" in out
                and "FLY THE 0 DEG TABLE" in out and "courses/pq1/traj_loop21_yaw_tilt00.csv" in out and "TAKEOFF" not in ph,
                "pad_tilt_planned_refused: a camera 7 deg off the plan is refused, naming both tilts and the table to use",
                str(sorted(set(ph))))
    if name == "guess_low":
        chk("GUESS 0.40" in out, "guess_low: the verdict warns that the hover throttle is a guess")
    if name == "hover_steps" and runs:
        c = cmds(runs[0])
        recs = [r for r in iter_records(os.path.join(runs[0], "flight.aigplog")) if r["type"] == "data" and r["topic"] == "cmd"]
        hov = [(r["timestamp_ns"] * 1e-9, dict(zip(r["fields"], r["values"]))) for r in recs if r["values"][0] == "HOVER"]
        refs = [x["z_ref_up"] for _, x in hov]
        # the reference visits exactly the two steps and nothing beyond them: clamped at each target
        chk(refs and abs(min(refs) - 0.55) < 1e-6 and abs(max(refs) - 0.9) < 1e-6,
            "hover_steps: the reference spans exactly 0.55-0.90 m (the two steps, and never past either)",
            f"{min(refs):.3f}-{max(refs):.3f}" if refs else "no hover")
        # ...and moves at the slew, never jumps: 0.3 m/s at FAST's --climb-mps / --descent-mps
        rates = [abs(refs[i + 1] - refs[i]) / max(hov[i + 1][0] - hov[i][0], 1e-3) for i in range(len(hov) - 1)]
        chk(rates and max(rates) < 0.3 * 1.5,
            "hover_steps: the reference ramps at 0.3 m/s between steps (no jump)", f"fastest {max(rates):.2f} m/s" if rates else "-")
        ev = open(os.path.join(runs[0], "events.txt"), encoding="utf-8").read()
        # the event column (the run's own path has "hover_steps" in it, so not a substring match)
        moves = [ln for ln in ev.splitlines() if len(ln.split()) > 1 and ln.split()[1] == "hover_step"]
        # 1.5 s at 0.6, then 0.9 (arrive 2.5), 0.55 (5.17), 0.9 (7.83), 0.55 (10.5): the moves
        # start at 1.5, 4.0, 6.67 and 9.33 s of a 10 s hover -- four, in this order
        want = ["0.60 -> 0.90", "0.90 -> 0.55", "0.55 -> 0.90", "0.90 -> 0.55"]
        got = [next((w for w in want if w in ln), "?") for ln in moves]
        chk(got == want, "hover_steps: four moves in 10 s, 0.6 -> 0.9 -> 0.55 -> 0.9 -> 0.55 (1.5 s dwells, 0.3 m/s)",
            " | ".join(got) or "no hover_step events")
        # the fake quad follows: |z_up - z_ref_up| stays under 0.3 m from the first move on. A
        # 0.3 m/s ramp into the omega 1.5 rad/s loop lags ~0.2 m (measured 0.23 on the first run);
        # a jump in the reference would read as the whole step, 0.35 m
        err = [abs(x["z_up"] - x["z_ref_up"]) for t, x in hov if t - hov[0][0] > 2.0]
        chk(err and max(err) < 0.3, "hover_steps: the altitude follows the profile within 0.3 m through every step",
            f"worst {max(err):.2f} m" if err else "-")
        chk("hover profile: 1.5 s at 0.6 m, then 0.9 -> 0.55 m" in out, "hover_steps: the profile is announced at the start")
    if name == "gate_map" and runs:
        recs = [r for r in iter_records(os.path.join(runs[0], "flight.aigplog")) if r["type"] == "data"]
        mg = [dict(zip(r["fields"], r["values"])) for r in recs if r["topic"] == "mapgate"]
        assoc = [dict(zip(r["fields"], r["values"])) for r in recs if r["topic"] == "assoc"]
        fused = [g for g in mg if g["accepted"] == 1]
        chk(len(fused) > 30 and len(assoc) > 5, "gate_map: mapgate and assoc topics in the log", f"{len(fused)} fused, {len(assoc)} assoc")
        chk(fused and all(g["status"] == "matched" for g in fused) and {g["gate"] for g in fused} >= {"1", "2"},
            "gate_map: sightings matched to the map's gates by label", str(sorted({g["gate"] for g in fused})))
        chk(not [g for g in mg if g["status"] in ("no_match", "lost")], "gate_map: nothing unmatched or lost on the fake",
            str({g["status"] for g in mg}))
        i_fix = out.index("map_fixes") if "map_fixes" in out else -1
        i_lift = out.index("liftoff") if "liftoff" in out else -1
        chk(0 <= i_fix < i_lift, "gate_map: the map fixes came before liftoff, on the pad")
        chk(assoc and assoc[-1]["n_reloc"] == 0 and assoc[-1]["sig_h"] < 1.0, "gate_map: never lost, sigma_h under 1 m at the end",
            f"sig_h {assoc[-1]['sig_h']:.2f}" if assoc else "")
    if name == "angle_override":
        chk("comes on with the override switch" in out, "angle_override: ANGLE accepted from the aux table")
    if name == "tilt":
        chk("not ready" in out and "READY" in out, "tilt: verdict failed while tilted, then passed")
        before = out.split("verdict        READY")[0]
        chk(" engage " not in before and "RC stream started" in before,
            "tilt: streaming throttle minimum from the start, no engage before the verdict passed")
    if name == "armed_at_start":
        chk("BOOT_ARMED" in out, "armed_at_start: waited for the pilot's disarm")
        before = out.split("FC disarmed; starting")[0]
        chk("RC stream started" not in before and "override config" not in before,
            "armed_at_start: nothing sent and no CLI while armed")
    if name == "handback":
        chk(len(runs) == 1, "handback: one run")
        if runs:
            m, c = meta(runs[0]), cmds(runs[0])
            chk(m["engaged"] and m["handback"] and not m["killed"], "handback: engaged, handed back, not killed")
            hb = [x for x in c if x["phase"] == "HANDBACK"]
            lim = m["args"]["hover_throttle"] + m["args"]["thr_band"]
            chk(hb and all(x["streaming"] == 1 and x["throttle"] <= lim + 1e-9 for x in hb),
                "handback: the stream keeps a descent command ready, inside the throttle limits",
                f"{len(hb)} ticks, max {max(x['throttle'] for x in hb) if hb else 0:.3f} <= {lim:.2f}")
            chk("handback " in out and "LAND" not in [x["phase"] for x in c[c.index(hb[0]):]] if hb else False,
                "handback: override off stays handed back (no re-engage without override on)")
    if name == "arm_early":
        chk(runs and meta(runs[0])["engaged"], "arm_early: armed during PREFLIGHT, then engaged by override")
    if name in ("handback_reengage", "handback_reengage_course") and runs:
        m, ph = meta(runs[0]), [x["phase"] for x in cmds(runs[0])]
        i = ph.index("HANDBACK") if "HANDBACK" in ph else None
        chk(i is not None and "LAND" in ph[i:] and "SETTLE" in ph[i:] and m["handback"],
            "handback_reengage: override back on after a handback lands gently")
        # 2026-09-22: the landing's horizontal reference is where the drone IS at the re-engage,
        # not the pad's hover point set at takeoff
        ev = topic(runs[0], "event")
        t_re = next((e["t"] for e in ev if e["kind"] == "engage" and "after a handback" in e["detail"]), None)
        hov, est = topic(runs[0], "hover"), topic(runs[0], "est")
        h0 = next((x for x in hov if t_re is not None and x["t"] >= t_re), None)
        e0 = min(est, key=lambda x: abs(x["t"] - t_re)) if (t_re is not None and est) else None
        if hov:      # the level law has no hover topic; the course variant below is where this bites
            chk(h0 is not None and e0 is not None and math.hypot(h0["p_ref_n"] - e0["px"], h0["p_ref_e"] - e0["py"]) < 0.05,
                f"{name}: the landing's reference is the estimate at the re-engage (< 0.05 m)",
                f"ref ({h0['p_ref_n']:.2f}, {h0['p_ref_e']:.2f}) est ({e0['px']:.2f}, {e0['py']:.2f})" if h0 and e0 else "no record")
        chk(t_re is not None and "landing from here (N" in next(e["detail"] for e in ev if e["kind"] == "engage" and "after a handback" in e["detail"]),
            f"{name}: the re-engage names where it lands from")
    if name == "handback_pad":
        chk(p.returncode == 0 and len(runs) == 1, "handback_pad: one run, exit 0")
        if runs:
            c = cmds(runs[0])
            ph = [x["phase"] for x in c]
            chk("HANDBACK" in ph and "SETTLE" in ph and "LAND" not in ph and "TAKEOFF" not in ph,
                "handback_pad: RAMP -> HANDBACK -> SETTLE, never TAKEOFF or LAND", str(sorted(set(ph))))
            hb = [x["throttle"] for x in c if x["phase"] == "HANDBACK"]
            chk(hb and max(hb) <= 0.06 + 0.01, "handback_pad: idle streamed through the handback on the pad",
                f"max throttle {max(hb):.3f}" if hb else "no HANDBACK ticks")
            chk("override back on before the takeoff: staying down" in out, "handback_pad: the SETTLE says why")
            chk(meta(runs[0])["end_reason"] == "pilot disarmed in WAIT_DISARM", "handback_pad: ends on the pilot's disarm",
                meta(runs[0])["end_reason"])
    if name == "course_lost_land":
        chk(p.returncode == 0 and len(runs) == 1, "course_lost_land: one run, exit 0")
        if runs:
            ev = topic(runs[0], "event")
            drop = next((e for e in ev if e["kind"] == "info" and e["detail"].startswith("fake vision drop")), None)
            land = next((e for e in ev if e["kind"] == "phase" and e["detail"].startswith("LAND")), None)
            t_out = float(re.search(r"\(t ([\d.]+)\)", drop["detail"]).group(1)) + 3.0 if drop else None
            chk(land is not None and "map fixes lost: no accepted sighting for 5 s in COURSE" in land["detail"],
                "course_lost_land: the run lands with the lost-track reason", land["detail"][:90] if land else "no LAND")
            # 5 s after the last ACCEPTED fix, which sits up to a frame before the outage
            chk(land is not None and t_out is not None and 4.8 <= land["t"] - t_out <= 5.4,
                "course_lost_land: 5 s into the outage (a frame early, a tick late)",
                f"{land['t'] - t_out:.2f} s" if land and t_out else "-")
            chk(not any(e["kind"] == "course_hold" for e in ev), "course_lost_land: no hold (fly_on)")
            chk(meta(runs[0])["end_reason"] == "pilot disarmed in WAIT_DISARM", "course_lost_land: ends on the pilot's disarm")
    if name == "course_lost_no_land":
        chk(p.returncode == 0 and len(runs) == 1, "course_lost_no_land: one run, exit 0")
        if runs:
            ev = topic(runs[0], "event")
            drop = next((e for e in ev if e["kind"] == "info" and e["detail"].startswith("fake vision drop")), None)
            t_out = float(re.search(r"\(t ([\d.]+)\)", drop["detail"]).group(1)) + 3.0 if drop else None
            lands = [e for e in ev if e["kind"] == "phase" and e["detail"].startswith("LAND")]
            chk(not any("map fixes lost" in e["detail"] for e in lands), "course_lost_no_land: no landing for the lost track",
                "; ".join(e["detail"][:80] for e in lands))
            errs = [e for e in ev if e["kind"] == "ERROR" and "no accepted map fix" in e["detail"]]
            chk(len(errs) >= 2, "course_lost_no_land: a loud, repeated ERROR while the fixes are missing", str(len(errs)))
            c = topic(runs[0], "cmd")
            still = [x for x in c if x["phase"] == "COURSE" and t_out is not None and x["t"] >= t_out + 11.0]
            chk(bool(still), "course_lost_no_land: 11 s into the outage the drone is still flying the course",
                f"{len(still)} COURSE ticks past t_out+11")
            chk(not any(e["kind"] == "KILL" for e in ev), "course_lost_no_land: no kill")
    if name == "course_law_raises":
        chk(p.returncode == 0 and len(runs) == 1 and "Traceback" not in p.stderr,
            "course_law_raises: the process lives (exit 0, no traceback on stderr)")
        if runs:
            ev = topic(runs[0], "event")
            ph = phases(runs[0])
            fail = next((e for e in ev if e["kind"] == "FAIL" and "course law raised RuntimeError" in e["detail"]), None)
            tb = [e for e in ev if e["kind"] == "traceback"]
            land = next((e for e in ev if e["kind"] == "phase" and e["detail"].startswith("LAND")), None)
            chk(fail is not None and tb and any("scripted failure" in e["detail"] for e in tb),
                "course_law_raises: the exception and its traceback are in the log", f"{len(tb)} traceback lines")
            chk(land is not None and "course law raised RuntimeError" in land["detail"],
                "course_law_raises: the run lands on the hover law with the reason", land["detail"][:80] if land else "no LAND")
            chk("COURSE" in ph and "LAND" in ph and "SETTLE" in ph and ph.index("LAND") > ph.index("COURSE"),
                "course_law_raises: COURSE -> LAND -> SETTLE", str(sorted(set(ph))))
            chk(meta(runs[0])["end_reason"] == "pilot disarmed in WAIT_DISARM", "course_law_raises: ends on the pilot's disarm",
                meta(runs[0])["end_reason"])
    if name == "cells_pinned_ok":
        chk(p.returncode == 0 and len(runs) == 1, "cells_pinned_ok: one run, exit 0")
        chk("4S (pinned)" in out and "(min 3.4 on the pad; no floor in flight)" in out,
            "cells_pinned_ok: the battery check says 4S (pinned) and the pad floor 3.4 V/cell "
            "(min_cell_v 3.4: what Gollum 0185 flew, the default since 2026-09-24; 3.6 through 0192)")
        if runs:
            chk("LAND" in phases(runs[0]) and "battery" not in (meta(runs[0]).get("land_reason") or ""),
                "cells_pinned_ok: the flight is not landed by the battery rule", str(meta(runs[0]).get("land_reason")))
    if name == "cuda_require_refused":
        chk(p.returncode == 2 and not runs and "--native-cuda require needs --native detector/both" in p.stderr,
            "cuda_require_refused: refused at parse time with the reason, no run", p.stderr.strip().splitlines()[-1][:120] if p.stderr.strip() else "no stderr")
    if name == "cells_pinned_refuse":
        chk(not runs and "verdict        READY" not in out, "cells_pinned_refuse: never ready, no run")
        chk(any(re.match(r"\s*[\d.]+\s+check\s+FAIL battery: 16\.\d+ V, 6S \(pinned\), 2\.7\d V/cell", ln) for ln in out.splitlines()),
            "cells_pinned_refuse: the fake's 16.4 V as 6S is 2.73 V/cell, refused")
    if name == "disarm_mid":
        if runs:
            m = meta(runs[0])
            chk(m["engaged"] and m["end_reason"] == "pilot disarmed in HOVER", "disarm_mid: pilot's disarm ends it",
                m["end_reason"])
    if name == "override_first":
        chk(len(runs) == 1, "override_first: one run")
        if runs:
            m, ph = meta(runs[0]), phases(runs[0])
            chk(not m["engaged"] and "RAMP" not in ph, "override_first: override on before the arm never engages")
    if name == "manual":
        chk(len(runs) == 1, "manual (armed early, override never on): one run")
        if runs:
            m = meta(runs[0])
            chk(not m["engaged"], "manual: logged, never engaged", m["end_reason"])
    if name in ("course_hold", "course_hold_land", "course_fly_on"):
        chk(p.returncode == 0 and len(runs) == 1, f"{name}: one run, exit 0")
    if name in ("course_hold", "course_hold_land", "course_fly_on") and runs:
        ev = topic(runs[0], "event")
        crs = topic(runs[0], "course")
        hov = topic(runs[0], "hover")
        est = topic(runs[0], "est")
        t_course = next((e["t"] for e in ev if e["kind"] == "phase" and e["detail"].startswith("COURSE")), None)
        drop = next((e for e in ev if e["kind"] == "info" and e["detail"].startswith("fake vision drop")), None)
        holds = [e for e in ev if e["kind"] == "course_hold"]
        resumes = [e for e in ev if e["kind"] == "course_resume"]
        chk(t_course is not None and drop is not None, f"{name}: COURSE began and the fake outage was armed")
        t_drop = float(re.search(r"\(t ([\d.]+)\)", drop["detail"]).group(1)) + 3.0 if drop else None
        if name == "course_fly_on":
            chk(not holds and not resumes and "lost:" in out and "fly_on" in out,
                "course_fly_on: no hold under the outage, the console says fly_on")
            chk(all(int(x["hold"]) == 0 for x in crs) and crs, "course_fly_on: every course record hold 0")
            # blind on the IMU the fake's estimate drifts; the flown behaviour flies on until a
            # guard lands it or the fixes return and it reaches the stop -- either way, no hold
            chk("LAND" in phases(runs[0]) and ("outside the fence box" in out or "off the path" in out or "stop reached" in out),
                "course_fly_on: flies on blind until a guard lands it, or the stop",
                next((ln.strip()[:90] for ln in out.splitlines() if "phase          LAND" in ln), "no LAND"))
        else:
            # the fake's blind estimate can wander out of every gate's field after the resume
            # and hold AGAIN; the first hold is the one the outage was built for
            chk(len(holds) >= 1, f"{name}: the outage produces a hold", str(len(holds)))
        if holds and t_drop is not None:
            t_hold = holds[0]["t"]
            t_first_end = resumes[0]["t"] if resumes else float("inf")
            # 3 s after the last ACCEPTED fix, which sits up to a frame before the outage: 2.8-3.4
            chk(2.8 <= t_hold - t_drop <= 3.4, f"{name}: the hold begins 3 s into the outage (a frame early, a tick late)",
                f"{t_hold - t_drop:.2f} s")
            # the hover reference is the estimate at that instant, and the height is held where it was
            e0 = min(est, key=lambda x: abs(x["t"] - t_hold))
            h0 = next((x for x in hov if x["t"] >= t_hold), None)
            chk(h0 is not None and math.hypot(h0["p_ref_n"] - e0["px"], h0["p_ref_e"] - e0["py"]) < 0.05,
                f"{name}: the hold's reference is the estimate at the loss (< 0.05 m)",
                f"ref ({h0['p_ref_n']:.2f}, {h0['p_ref_e']:.2f}) est ({e0['px']:.2f}, {e0['py']:.2f})" if h0 else "no hover record")
            held = [x for x in crs if int(x["hold"]) == 1 and x["t"] < t_first_end]
            chk(held and len({round(x["s"], 3) for x in held}) == 1,
                f"{name}: the course record says hold 1 at one frozen s through the hold", f"{len(held)} records")
            # the sweep: 15 deg/s about the heading at the loss, reversing at +-span (30 here)
            sw = [x for x in hov if t_hold + 0.3 <= x["t"] <= t_hold + 1.5]
            rate = (abs(hc.wrap_pi(math.radians(sw[-1]["yaw_ref"] - sw[0]["yaw_ref"]))) / (sw[-1]["t"] - sw[0]["t"])
                    if len(sw) > 2 else 0.0)
            chk(len(sw) > 2 and abs(math.degrees(rate) - 15.0) < 1.5, f"{name}: the sweep runs at 15 +- 1.5 deg/s",
                f"{math.degrees(rate):.1f} deg/s over {len(sw)} records")
            # the fake plant does not turn on the yaw stick, so the sweep is read on the REFERENCE
            # (the field the board logs too); the event prints the heading to the degree
            yaw0 = math.radians(float(re.search(r"about yaw (-?[\d.]+) deg", holds[0]["detail"]).group(1)))
            span = 30.0 if name == "course_hold" else 90.0
            t_land = next((e["t"] for e in ev if e["kind"] == "phase" and e["detail"].startswith("LAND")), None)
            t_end = resumes[0]["t"] if resumes else (t_land if t_land else max(x["t"] for x in hov))
            dev = [abs(hc.wrap_pi(math.radians(x["yaw_ref"]) - yaw0)) for x in hov if t_hold <= x["t"] < t_end]
            long_enough = t_end - t_hold >= span / 15.0 + 0.2          # the first reversal is span/rate in
            chk(dev and max(dev) <= math.radians(span + 0.6) and (not long_enough or max(dev) > math.radians(span - 1.0)),
                f"{name}: the sweep reaches, and never exceeds, +-{span:g} deg about the heading at the loss",
                f"max {math.degrees(max(dev)) if dev else 0:.1f} deg over {t_end - t_hold:.1f} s of hold")
        if name == "course_hold":
            chk(len(resumes) == 1 and holds and 0.0 < resumes[0]["t"] - (t_drop + 8.0) <= 1.0,
                "course_hold: the resume fires within 1 s of the sightings returning (outage 3-11 s: ends 8 s after the hold's due time)",
                f"{resumes[0]['t'] - (t_drop + 8.0):.2f} s" if resumes and t_drop else "no resume")
            if resumes and holds:
                s_hold = float(re.search(r"at s ([\d.]+) m", holds[0]["detail"]).group(1))
                after = [x for x in crs if x["t"] > resumes[0]["t"] and int(x["hold"]) == 0]
                chk(after and abs(after[0]["s"] - s_hold) < 0.5, "course_hold: the course resumes within 0.5 m of the arc length it left",
                    f"s {after[0]['s']:.2f} vs {s_hold:.2f}" if after else "no course record after the resume")
            # The fake plant has no horizontal physics (its IMU reports only vibration noise
            # sideways, seqlib/fakes.py), so blind, the estimate wanders ~1 m/s whatever the
            # sticks say, and the hover law cannot hold it: what a fake flight can prove is
            # that the course carries on from the resume -- the tracker advances well past the
            # arc length it held at -- not that the drone stayed put.
            if resumes:
                s_hold = float(re.search(r"at s ([\d.]+) m", holds[0]["detail"]).group(1))
                s_after = [x["s"] for x in crs if x["t"] > resumes[0]["t"] and int(x["hold"]) == 0]
                # how far it gets before the fake's wander trips a guard varies (1.7-15 m seen); 1 m is the
                # proof that the tracker was re-engaged and marched, which is what is being tested
                chk(s_after and max(s_after) >= s_hold + 1.0,
                    "course_hold: after the resume the tracker advances 1 m or more past the arc length it held at",
                    f"s {s_hold:.1f} -> {max(s_after):.1f} m" if s_after else "no course record after the resume")
            chk(meta(runs[0])["end_reason"] == "pilot disarmed in WAIT_DISARM",
                "course_hold: the flight ends on the pilot's disarm", meta(runs[0])["end_reason"])
            t_land = next((e["t"] for e in ev if e["kind"] == "phase" and e["detail"].startswith("LAND")), float("inf"))
            chk(resumes and resumes[0]["t"] < t_land, "course_hold: the first hold ended in a resume, not a landing")
        if name == "course_hold_land":
            land = next((e for e in ev if e["kind"] == "phase" and e["detail"].startswith("LAND")), None)
            chk(not resumes and land is not None and "lost 5 s" in land["detail"] and holds
                and 4.98 <= land["t"] - holds[0]["t"] <= 5.4,   # 4.98: one 50 Hz tick of rounding (5.00 printed, under 5.0, on a loaded run)
                "course_hold_land: still lost after --course-lost-max-s 5, the hold lands with the reason",
                (land["detail"][:80] + f" at +{land['t'] - holds[0]['t']:.2f} s") if land and holds else "no LAND")
    if name == "console_quiet":
        chk(p.returncode == 0 and len(runs) == 1, "console_quiet: one run, exit 0")
        lines = out.splitlines()
        chk(not any(re.match(r"\s*[\d.]+\s+(check|verdict_at_arm)\s+PASS", ln) for ln in lines),
            "console_quiet: no PASS check on the console")
        chk(any("console: problems only" in ln for ln in lines) and any("verdict        READY" in ln for ln in lines),
            "console_quiet: the console says so, and still prints the READY verdict")
        if runs:
            ev = open(os.path.join(runs[0], "events.txt"), encoding="utf-8").read()
            n_pass = len(re.findall(r"^\s*[\d.]+\s+check\s+PASS", ev, re.M))
            chk(n_pass >= 15, "console_quiet: every PASS check is in events.txt", f"{n_pass} check PASS lines")
    if name == "console_fail":
        chk(not runs and "verdict        READY" not in out, "console_fail: never ready, no run")
        lines = out.splitlines()
        chk(not any(re.match(r"\s*[\d.]+\s+(check|verdict_at_arm)\s+PASS", ln) for ln in lines)
            and any(re.match(r"\s*[\d.]+\s+check\s+FAIL override mask", ln) for ln in lines),
            "console_fail: the failing check is on the console, the passing ones are not")
    if name == "bad_mask":
        chk(not runs and " engage " not in out and "verdict        READY" not in out,
            "bad_mask: never ready, never engaged, no run")
        chk("covers ARM" in out, "bad_mask: the verdict names the problem")
    if name == "two_flights":
        chk(len(runs) == 2 and [os.path.basename(r)[:4] for r in runs] == ["0001", "0002"],
            "two_flights: two consecutive runs in one session", str([os.path.basename(r) for r in runs]))
        chk(all(meta(r)["engaged"] for r in runs), "two_flights: both engaged")
    if name == "camera" and runs:
        m = meta(runs[0])
        v = m.get("video") or {}
        mkv = os.path.join(runs[0], "camera.mkv")
        chk(os.path.exists(mkv) and os.path.getsize(mkv) > 0 and v.get("frames", 0) > 0 and v.get("preroll_frames", 0) > 0,
            "camera: camera.mkv with pre-roll frames", str(v))
        frames = sum(1 for r in iter_records(os.path.join(runs[0], "flight.aigplog"))
                     if r["type"] == "data" and r["topic"] == "camera_frame")
        chk(frames > 100, "camera: camera_frame records in the log", str(frames))

if not have_x264:
    print("SKIP camera scenario: no x264enc in GStreamer")
elif VIRTUAL:
    print("SKIP camera scenario: GStreamer runs on the wall clock, not the virtual one")
print(f"\n{'ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'}  ({tmp})")
sys.exit(1 if fails else 0)
