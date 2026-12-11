#!/usr/bin/env python3
"""--gate-detector: can the experiment's command actually run? Nothing about the detector.

The v2 gate path is Neel's and Alex's and they validated it; this file does not re-test
it. What it tests is the PROCEDURE around it, which is the part that changed:

Until 2026-09-19 a COURSE run could not use v2 at all -- `--gate-map` with any
non-classical mode and `--native detector/both` was refused at parse time, because the
native GateDetector overrode `observe_all` (the map path's entry point) with the C++
classical cascade and so never reached the DET_CORNERS_V2 dispatch. The refusal was the
honest thing to do while that was true. It is not true now: the native class overrides
`_observe_all_classical` and inherits `observe_all`.

So: the parser accepts the flight plan's own course command in every mode, and the
parameters the detector's worker gets (params.export() in its cfg since 2026-09-21; the
environment before) are set the way each mode needs. A mode that parses but
leaves DET_CORNERS_V2 at 0 would fly the classical detector while the console said
otherwise, and that silent failure is what this file and PREFLIGHT's `native modules`
check are both aimed at.

Run it: py -3.14 onboard/test_gate_detector_modes.py  (or any interpreter that can
import start_sequence; nothing here touches a serial port, a camera or the FC).
Companions: flight_client/test_gate_detector_v2_path.py section 5 (the native class
inherits the dispatch) and onboard/test_gate_hold.py's "--gate-detector" block (the
single gate's own mode logic, theirs). Seconds to run, unlike test_start_sequence.py.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]
import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_detector_modes")

import start_sequence as ss                                        # noqa: E402


def P(name):
    """The parameter as the worker will get it (typed; the environment carried strings)."""
    return params.get(name, live=True)

# gate_hover.yaml's course (mode 4) as gate_hover.sh assembled it, with --gates 6's
# stop knot: roughly the command flight_plans/2026-09-19_pm.md section 4 ran. Both
# the launcher and the yaml are gone since 2026-09-20 (then `./run DRONE course`, itself removed 2026-12-08,
# and runs/course.yaml); this list stays because what it tests is the PARSER, and
# onboard/test_run_profiles.py checks it against the profile that replaced it --
# including the three values here that went stale before the move.
COURSE = [
    "--law", "course", "--pos-kp", "1.2", "--pos-kd", "2.0", "--pos-ki", "0.15", "--course-kx-xy", "1.2", "--course-kv-xy", "2.0", "--course-ki-xy", "0.15", "--fc-mode", "angle", "--override-mask", "15",
    "--gate-source", "camera", "--gate-map", "--gate-map-tau-c", "0",
    "--hover-alt", "1.35", "--course-stop-after-gate", "gate_5",
    "--course-cruise", "1.8", "--course-tilt-max-deg", "10",
    "--course-corridor-m", "2.5", "--course-yaw", "handoff",
    "--max-flight-s", "120", "--course-stop-past-m", "3",
    "--control", "pid", "--rc-hz", "100",
    "--poll-hz", "imu=200,attitude=50,altitude=2,rc=5,battery=1",
    "--gate-tap-width", "960", "--max-session-s", "300", "--hover-s", "1",
]
# (hover_box.yaml's single-gate hold, GATE, went with runs/hover.yaml on 2026-09-24: --gate-map
#  is always on in this repository -- a store_true whose default is True, no --no-gate-map -- so
#  the single gate is not a run the parser can be asked for any more.)
# --native-cuda require is the default since 2026-09-24 (what Gollum 0185 flew) and is refused at
# parse time with the Python detector (--native off) or the classical mode, which have no CUDA
# stage: those command lines say `allow`, as a laptop or a classical run must.
CUDA_OK = ["--native-cuda", "allow"]
MODES = ("classical", "v2", "hybrid-v2-first", "hybrid-v1-first", "V1pV2", "learned")
ENV = ("DET_CORNERS_V2", "DET_V2_NATIVE", "GATE_DETECTOR_MODE", "DET_NATIVE", "ESKF15_NATIVE",
       "DET_VERIFIED_ONLY")

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


def parse(argv):
    """parse_args; argparse's exit becomes a message. (The ENV names used to be popped from
    os.environ here; parse_args now derives every one of them itself.)"""
    try:
        return ss.parse_args(argv), None
    except SystemExit as e:
        return None, str(e) or "SystemExit"


print("--- the course (--gate-map) in every mode, --native both: none of them refused")
for mode in MODES:
    a, err = parse(COURSE + ["--native", "both", "--no-start-pose-check",
                             "--min-cell-v", "3.4", "--gate-detector", mode]
                   + (CUDA_OK if mode == "classical" else []))
    chk(err is None, "--gate-map --native both --gate-detector %s" % mode, err or "")
    if a is None:
        continue
    v2 = mode != "classical"
    chk(P("DET_CORNERS_V2") is v2,
        "  DET_CORNERS_V2 (the worker gets it)", P("DET_CORNERS_V2"))
    chk(P("DET_V2_NATIVE") is v2,
        "  DET_V2_NATIVE (v2's C++ core, asked for by --native both)", P("DET_V2_NATIVE"))
    chk(P("GATE_DETECTOR_MODE") == mode,
        "  GATE_DETECTOR_MODE (gate_hold.mode / gate_detector.detector_mode read it)",
        P("GATE_DETECTOR_MODE"))
    chk(P("DET_NATIVE") is True and P("ESKF15_NATIVE") is True,
        "  --native both still sets the detector AND the estimator")
    rows = {r[0]: r for r in ss.StartSequence._worker_params(type("S", (), {"a": a})())}
    chk(rows.get("GATE_DETECTOR_MODE") == ["GATE_DETECTOR_MODE", mode, "derived: --gate-detector %s" % mode]
        and rows.get("DET_CALIB_FRAME_W") == ["DET_CALIB_FRAME_W", 960.0, "derived: --gate-tap-width"],
        "  the worker's cfg rows carry the mode and the 960 px tap width, each with its source",
        (rows.get("GATE_DETECTOR_MODE"), rows.get("DET_CALIB_FRAME_W")))

print("--- the same modes on the PYTHON detector (--native off): v2 on, its C++ core off")
for mode in ("v2", "hybrid-v2-first", "hybrid-v1-first", "V1pV2"):
    a, err = parse(COURSE + ["--native", "off", "--gate-detector", mode] + CUDA_OK)
    chk(err is None, "--gate-map --native off --gate-detector %s" % mode, err or "")
    if a is not None:
        chk(P("DET_CORNERS_V2") is True, "  DET_CORNERS_V2 true")
        chk(P("DET_V2_NATIVE") is False, "  DET_V2_NATIVE false (no C++ asked for)",
            P("DET_V2_NATIVE"))

print("--- the default is V1pV2 since 2026-09-21 pm (classical until then): no flag = V1pV2, v2 in the parameters")
a, err = parse(COURSE + ["--native", "both"])
chk(err is None and a is not None and a.gate_detector == "V1pV2",
    "no --gate-detector = V1pV2 (classical until 2026-09-21 pm)", "" if a is None else a.gate_detector)
chk(P("DET_CORNERS_V2") is True, "  DET_CORNERS_V2 true", P("DET_CORNERS_V2"))
chk(P("DET_V2_NATIVE") is True, "  DET_V2_NATIVE true (--native both)", P("DET_V2_NATIVE"))
print("--- classical, typed, still keeps v2 off in the parameters")
a, err = parse(COURSE + ["--native", "both", "--gate-detector", "classical"] + CUDA_OK)
chk(err is None and a is not None and a.gate_detector == "classical",
    "--gate-detector classical", "" if a is None else a.gate_detector)
chk(P("DET_CORNERS_V2") is False, "  DET_CORNERS_V2 false", P("DET_CORNERS_V2"))
chk(P("DET_V2_NATIVE") is False, "  DET_V2_NATIVE false", P("DET_V2_NATIVE"))

print("--- the old spelling of V1pV2 still parses, and canonicalises to V1pV2")
a, err = parse(COURSE + ["--native", "both", "--gate-detector", "hybrid-merge"])
chk(err is None, "--gate-detector hybrid-merge (V1pV2's name before 2026-09-20)", err or "")
chk(a is not None and a.gate_detector == "V1pV2",
    "  ...parses AS V1pV2", "" if a is None else a.gate_detector)
chk(P("GATE_DETECTOR_MODE") == "V1pV2",
    "  ...and the worker's GATE_DETECTOR_MODE says V1pV2, not the alias",
    P("GATE_DETECTOR_MODE"))

print("--- an unknown mode is still refused, so a typo cannot fly the wrong detector")
for bad in ("v3", "hybrid", "v2-first", "V2"):
    a, err = parse(COURSE + ["--native", "both", "--gate-detector", bad])
    chk(err is not None, "--gate-detector %r refused" % bad, "ACCEPTED" if err is None else "")

print("--- the PUBLISH GATE is set, and cannot be off by accident")
for mode in MODES:
    a, err = parse(COURSE + ["--native", "both", "--no-start-pose-check",
                             "--min-cell-v", "3.4", "--gate-detector", mode]
                   + (CUDA_OK if mode == "classical" else []))
    chk(P("DET_VERIFIED_ONLY") is True,
        "  --gate-detector %s sets DET_VERIFIED_ONLY true" % mode,
        P("DET_VERIFIED_ONLY"))


def parse_with(env, argv):
    """parse_args with one parameter pre-set, as a run yaml's params: block would set it
    (until 2026-09-21: as its env: block or a board shell would have left it)."""
    params.override(env, "test: a run yaml's params:")
    try:
        return ss.parse_args(argv), None
    except SystemExit as e:
        return None, str(e) or "SystemExit"


for mode in ("v2", "hybrid-v2-first", "hybrid-v1-first", "V1pV2"):
    a, err = parse_with({"DET_VERIFIED_ONLY": "0"},
                        COURSE + ["--native", "both", "--no-start-pose-check",
                                  "--min-cell-v", "3.4", "--gate-detector", mode])
    chk(err is not None, "  DET_VERIFIED_ONLY false + %s is REFUSED without --allow-unverified" % mode,
        "ACCEPTED" if err is None else "")
a, err = parse_with({"DET_VERIFIED_ONLY": "0"},
                    COURSE + ["--native", "both", "--no-start-pose-check", "--min-cell-v", "3.4",
                              "--gate-detector", "v2", "--allow-unverified"])
chk(err is None, "  ...and ACCEPTED with --allow-unverified", err or "")
a, err = parse_with({"DET_VERIFIED_ONLY": "0"},
                    COURSE + ["--native", "both", "--no-start-pose-check",
                              "--min-cell-v", "3.4", "--gate-detector", "classical"] + CUDA_OK)
chk(err is None, "  a classical run is not refused (there is no v2 to screen)", err or "")

print("--- learned is a --gate-map detector on the C++ v2 module: refused on the Python one")
import contextlib as _cl, io as _io                                 # noqa: E402
_e = _io.StringIO()
with _cl.redirect_stderr(_e):
    a, err = parse(COURSE + ["--native", "off", "--gate-detector", "learned"] + CUDA_OK)
chk(err is not None and "--gate-detector learned is a --gate-map detector" in _e.getvalue(),
    "--native off --gate-detector learned refused, saying why", "ACCEPTED" if err is None else _e.getvalue()[-160:])

print("--- this file states the expected parameters of every DECLARED mode (aigp.registry)")
# MODES above is this file's expectations, not a name list a reader uses: the names are declared once
# in aigp.registry (onboard/test_detector_names.py holds every reader to it). A mode declared there
# and missing here has no stated parameters -- an unexercised mode: write its expectations above.
from aigp.registry import DETECTOR_MODE_NAMES                      # noqa: E402
chk(set(DETECTOR_MODE_NAMES) <= set(MODES), "every declared mode has its expectations here",
    sorted(set(DETECTOR_MODE_NAMES) - set(MODES)))

print()
print("FAILED: %s" % fails if fails else "all checks passed")
sys.exit(1 if fails else 0)
