#!/usr/bin/env python3
"""The day-one preflight's bench stand-ins are literal (tools/replay/preflight_standins.yaml) and only checked against the excerpt.

    python3 tools/test_preflight_standins.py

Neel 2026-11-23: "NOTHING not deterministic". Covers preflight_day_one.standins: the pinned values come back exactly, twice the
same; the RATE box ids differ from the recorded ones only by ANGLE (1) -> 35; a profile that is neither RATE nor tilted gets none;
an excerpt that disagrees with the file (another drone, another tilt) is refused, never re-derived.
"""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "onboard")]

import yaml                                                          # noqa: E402
import preflight_day_one as pf                                       # noqa: E402

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


pin = yaml.safe_load(open(os.path.join(REPO, pf.STANDINS_FILE), encoding="utf-8"))
cases = yaml.safe_load(open(os.path.join(REPO, "tools", "replay", "cases.yaml"), encoding="utf-8"))
rec = cases["replay"]["gollum_0185"]["fc"]["box_ids"]
chk(pin["rate"]["box_ids"] == [35 if b == 1 else b for b in rec],
    "the pinned RATE box ids are the recorded ones with ANGLE (1) named by unused id 35, nothing else")
chk(os.path.isfile(os.path.join(REPO, pin["tilt"]["course_se3_table"])), "the pinned se3 table is on disk", pin["tilt"]["course_se3_table"])

real = pf.excerpt_tilt_deg
pf.excerpt_tilt_deg = lambda: (pin["excerpt_drone"], float(pin["excerpt_camera_tilt_deg"]))
a = types.SimpleNamespace(profile="course")
s1, s2 = pf.standins(a), pf.standins(a)
chk(s1 == s2, "the same stand-ins every time")
chk(s1 is not None and s1["rate"] and s1["box_ids"] == pin["rate"]["box_ids"] and s1["planned"] == float(pin["tilt"]["camera_tilt_planned_deg"])
    and s1["table"] == pin["tilt"]["course_se3_table"] and s1["tilt"] == float(pin["tilt"]["DET_CAMERA_TILT_DEG"]),
    "course (RATE, planned 25): exactly the file's values", s1)
chk(pf.standins(types.SimpleNamespace(profile="course_0185")) is None, "course_0185 (ANGLE, no planned tilt): no stand-ins")
for drone, tilt, why in (("gollum", float(pin["excerpt_camera_tilt_deg"]), "another drone"), (pin["excerpt_drone"], 3.0, "another tilt"),
                         (None, None, "no meta.json")):
    pf.excerpt_tilt_deg = lambda d=drone, t=tilt: (d, t)
    try:
        pf.standins(a)
        chk(False, f"an excerpt with {why} is refused")
    except RuntimeError as e:
        chk(("by hand" in str(e)) if drone else ("meta.json" in str(e)), f"an excerpt with {why} is refused, never re-derived", str(e)[:120])
pf.excerpt_tilt_deg = real

# The excerpt's drone and tilt come from its own meta.json, which travels with it: a board-shaped tree (calibration/<board> only,
# no calibration/frodo -- the push sends only the board's own) still reads them (audit 2026-12-05 finding 2: it read the tilt from
# calibration/frodo/camera_intrinsics.json, which never reached the board, and the replay rows failed there)
import json                                                          # noqa: E402
import tempfile                                                      # noqa: E402
tmp = tempfile.mkdtemp(prefix="pf_standins_")
saved = pf.REPO
try:
    os.makedirs(os.path.join(tmp, pf.EXCERPT))
    os.makedirs(os.path.join(tmp, "calibration", "gollum"))
    with open(os.path.join(tmp, pf.EXCERPT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"args": {"drone": "frodo"}, "camera_pitch": {"file_deg": 0.0, "tilt_deg": 0.149}}, f)
    pf.REPO = tmp
    got = pf.excerpt_tilt_deg()
    chk(got == ("frodo", 0.0), "board-shaped tree, no calibration/frodo: the excerpt's own meta.json gives ('frodo', 0.0)", got)
    with open(os.path.join(tmp, pf.EXCERPT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"args": {"drone": "frodo"}}, f)
    chk(pf.excerpt_tilt_deg() == ("frodo", None), "a meta.json with no camera_pitch: no tilt (refused above, never looked up)")
finally:
    pf.REPO = saved
    import shutil                                                    # noqa: E402
    shutil.rmtree(tmp, ignore_errors=True)

print("\nFAILED: " + ", ".join(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
