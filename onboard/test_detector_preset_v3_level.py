#!/usr/bin/env python3
"""--gate-detector V3_LEVEL: V3 plus the two gravity arms, and only under --gate-upright level.

The gravity arms (DET_V3_GRAVITY_POSE, DET_V3_GRAVITY_DROP_ONE) solve a gate's pose from three confirmed corners and the frame's
vertical. The vertical exists only under `--gate-upright level`; under `body` they would do nothing, silently, so the preset is
refused at parse time (PREFLIGHT, and the replay's build_detector) without it. PRESETS["V3"] is not changed.

  1. V3_LEVEL's parameters are V3's plus exactly the four gravity ones, at the values measured (2.5 px, 3.0 bars); V3's own
     parameters contain none of them;
  2. `--gate-detector V3_LEVEL --gate-upright level` parses, runs the base mode V1pV2 and every one of those parameters
     is at the preset's value from the source `derived: --gate-detector V3_LEVEL`;
  3. V3_LEVEL without `--gate-upright level` (the default body, or an explicit body) is REFUSED, naming the option;
  4. the plain V3 with the same arguments is NOT refused, and carries no gravity arm (the board's V3 is unchanged);
  5. where the C++ v2 is built: the parameters reach its corners config (gravity_pose, gravity_drop_one) under V3_LEVEL and not under V3.

Run: python onboard/test_detector_preset_v3_level.py   (any interpreter that imports start_sequence; part 5 needs the native
module). Break it on purpose: delete the `REQUIRES` entry and check 3 fails; drop a key from GRAVITY_ARMS and checks 1, 2, 5 fail.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]
import detector_presets as dp                                                   # noqa: E402

BASE = ["--drone", "gollum", "--profile", "course_0185", "--native-cuda", "allow"]
GRAVITY = {"DET_V3_GRAVITY_POSE": True, "DET_V3_GRAVITY_REPROJ_PX": 2.5, "DET_V3_GRAVITY_DROP_ONE": True,
           "DET_V3_GRAVITY_DROP_FACTOR": 3.0}
fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


CHILD = r'''
import json, sys
sys.path[:0] = %(paths)r
argv, keys = %(argv)r, %(keys)r
import params
import contextlib, io
err = io.StringIO()
try:
    from seqlib import args as A
    with contextlib.redirect_stderr(err):
        a = A.parse_args(argv)
except SystemExit as e:
    print(json.dumps({"error": (err.getvalue().strip().splitlines() or [str(e)])[-1]})); sys.exit(0)
snap = params.snapshot()
out = {"gate_detector": a.gate_detector, "mode": a.gate_detector_mode,
       "params": {k: [snap[k]["value"], snap[k]["source"]] for k in keys}}
native = {}
try:
    import _gate_v2_native  # noqa: F401
    import gate_v2_native as v2n
    import gate_detector as gd
    import camera_model as cm
    core = v2n.config(gd.CAMERA_MATRIX, cm.DIST_COEFFS, 960, 540, lcfg=gd.localize_config())
    native = {k: core["corners"].get(k) for k in ("gravity_pose", "gravity_drop_one", "gravity_reproj_px", "gravity_drop_factor")}
except ImportError as e:
    native = {"skip": str(e)}
out["native"] = native
print(json.dumps(out, default=str))
'''


def run(argv):
    paths = [HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")]
    code = CHILD % dict(paths=paths, argv=list(argv), keys=sorted(GRAVITY))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=600)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if r.returncode != 0 or not lines:
        return {"error": "child exit %d: %s" % (r.returncode, (r.stderr.strip().splitlines() or ["?"])[-1])}
    return json.loads(lines[-1])


def test_detector_preset_v3_level():
    v3, lv = dp.preset_params("V3"), dp.preset_params("V3_LEVEL")
    chk(not (set(GRAVITY) & set(v3)), "V3's own parameters hold no gravity arm", sorted(set(GRAVITY) & set(v3)))
    chk(lv == dict(v3, **GRAVITY), "V3_LEVEL = V3 + exactly the four gravity parameters",
        {k: (lv.get(k), v3.get(k)) for k in set(lv) ^ set(v3) | set(k for k in lv if lv[k] != v3.get(k))})

    ok = run(BASE + ["--gate-detector", "V3_LEVEL", "--gate-upright", "level"])
    chk("error" not in ok and ok["mode"] == "V1pV2" and ok["gate_detector"] == "V3_LEVEL",
        "V3_LEVEL with level parses and runs the base mode V1pV2", ok.get("error", ""))
    label = dp.label("V3_LEVEL")
    got = ok.get("params", {})
    chk(all(got.get(k, [None, ""])[0] == v and got[k][1] == label for k, v in GRAVITY.items()),
        "every gravity parameter is the preset's, source '%s'" % label, got)
    nat = ok.get("native", {})
    if "skip" in nat:
        print("SKIP part 5: _gate_v2_native is not built here (%s)" % nat["skip"])
    else:
        chk(nat.get("gravity_pose") is True and nat.get("gravity_drop_one") is True and nat.get("gravity_drop_factor") == 3.0,
            "the C++ corners config carries the arms under V3_LEVEL", nat)

    for extra, what in (([], "the default (body)"), (["--gate-upright", "body"], "an explicit body")):
        bad = run(BASE + ["--gate-detector", "V3_LEVEL"] + extra)
        chk("error" in bad and "--gate-upright level" in bad["error"] and "V3_LEVEL" in bad["error"],
            "V3_LEVEL with %s is refused, naming the option" % what, bad.get("error", bad))

    plain = run(BASE + ["--gate-detector", "V3"])
    chk("error" not in plain and plain["gate_detector"] == "V3", "V3 with body still parses", plain.get("error", ""))
    chk(all(plain["params"][k][0] is False or plain["params"][k][0] in (2.5, 3.0) and plain["params"][k][1] != dp.label("V3")
            for k in GRAVITY), "V3 carries no gravity arm (flags off, the two numbers are params.yaml's)", plain.get("params"))
    pn = plain.get("native", {})
    if "skip" not in pn:
        chk(not pn.get("gravity_pose") and not pn.get("gravity_drop_one"), "the C++ corners config has no gravity arm under V3", pn)
    chk(True, "preset names: %s" % (dp.NAMES,))
    assert not fails, fails


if __name__ == "__main__":
    test_detector_preset_v3_level()
    print("\n%d failed" % len(fails) if fails else "\nall passed")
    sys.exit(1 if fails else 0)
