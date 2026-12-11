#!/usr/bin/env python3
"""The v2 localize filter in C++ (gate_v2_native.NativeLocalizeFilter, native/detector_v2/filter_v2.cpp)
against the Python reference (gate_localize_filter_v2.LocalizeFilter), under the V3 candidate's two
localize arms: DET_V3_FILTER_COLOUR_GUARD_FIX and DET_V2_FILTER_MIN_CONFIRMED 3.

    python3 -s flight_client/test_localize_filter_native.py [--frames N] [--start S] [--flightlogs DIR]

The board flies the C++ filter (DET_V2_NATIVE). What the guard fix claims (docs/V3_CANDIDATE.md,
params.yaml): with the flight's colour thresholds neutralised (gate_detector.localize_config), the
Python filter skips its colour block (`colour_tests_active` false) and the C++ one did not, so the C++
refused `no_colour_stats` / `ring_not_red` on candidates the Python passed. With the fix the two are
the same filter. Checked here on recorded frames, every (usable, reason) of every candidate of every
frame, the two filters fed the same candidates and verdicts in order (their track windows evolve
side by side):

  1. V3's filter (min confirmed 3, guard fix ON): C++ == Python on every frame;
  2. the flown filter's threshold (min confirmed 4, guard fix ON): C++ == Python on every frame;
  3. guard fix OFF (V1pV2 as flown): the C++ DIFFERS from the Python on some frame -- the defect the
     fix removes, and the proof that 1 and 2 could fail.

The candidates are the flight's own: the V3 detector built as tools/replay/v1pv2_frames.py builds it
(the course profile, --native both, --gate-detector V3, the 960 px tap), GateDetector._v2_detect and
gate_detector._v2_judge on each frame of 0185's camera.mkv. Linux / WSL with the native modules and
the recorded runs' root (local.yaml `flightlogs:` or --flightlogs); skips otherwise. Under pytest:
60 frames from file frame 1690 (1717-1719 are frames where the guard fix changes the C++).
"""
import argparse
import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "onboard", "msp"), os.path.join(REPO, "onboard"), HERE,
           os.path.join(REPO, "tools", "replay"), os.path.join(REPO, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _skip_reason(flightlogs):
    try:
        import _gate_v2_native  # noqa: F401
    except ImportError as e:
        return "the native v2 module is not built here (%s)" % e
    import localcfg
    root = localcfg.flightlogs(flightlogs, required=False)
    if not root or not os.path.exists(os.path.join(root, "gollum", "0185_auto", "camera.mkv")):
        return "no gollum/0185_auto/camera.mkv under the recorded runs' root (%s)" % root
    return None


def run(start, n, flightlogs=None):
    import localcfg
    import v1pv2_frames as vf
    import params
    run_dir = os.path.join(localcfg.flightlogs(flightlogs), "gollum", "0185_auto")
    gd, det, _a = vf.build_detector("gollum", vf.calibration_for("gollum", vf.run_number(run_dir)), "V3")
    import cv2
    import gate_localize_filter_v2 as glf
    import gate_v2_native as v2n
    PyF, CppF = glf._PyLocalizeFilter, v2n.native_filter_class(glf)
    v3 = gd.localize_config()
    assert v3.min_confirmed == 3, v3.min_confirmed
    assert not glf.colour_tests_active(v3), "the flight's colour thresholds are not neutralised"
    flown = dataclasses.replace(v3, min_confirmed=4)
    cases = (("V3: min confirmed 3, guard fix ON", v3, True),
             ("flown threshold: min confirmed 4, guard fix ON", flown, True),
             ("guard fix OFF (V1pV2 as flown)", flown, False))
    # each case's two filters, built now: the C++ core reads the guard-fix switch when it is
    # built (gate_v2_native.config), i.e. at its first update -- so the switch is set per case
    # around that first call
    pairs = [(name, PyF(cfg), CppF(cfg), fix) for name, cfg, fix in cases]
    diff = {name: [] for name, *_ in cases}
    n_cand = 0
    fx = float(gd.FX)
    k = 0
    for fk, img in vf.frames_from_mkv(os.path.join(run_dir, "camera.mkv"), list(range(start, start + n))):
        if img.shape[1] != vf.TAP_W:
            img = cv2.resize(img, (vf.TAP_W, vf.TAP_H), interpolation=cv2.INTER_LINEAR)
        gcs = det._v2_detect(img)
        verdicts = [gd._V2Label(v[0] or "gate") for v in gd._v2_judge(gcs, img_bgr=img, K=gd.CAMERA_MATRIX)]
        n_cand += len(gcs)
        for name, pf, cf, fix in pairs:
            params.override({"DET_V3_FILTER_COLOUR_GUARD_FIX": fix}, "test_localize_filter_native")
            a = [tuple(x) for x in pf.update(k, list(gcs), verdicts, fx, img_bgr=img, K=gd.CAMERA_MATRIX)]
            b = [tuple(x) for x in cf.update(k, list(gcs), verdicts, fx, img_bgr=img, K=gd.CAMERA_MATRIX)]
            if a != b:
                diff[name].append((fk, a, b))
        k += 1
    params.override({"DET_V3_FILTER_COLOUR_GUARD_FIX": True}, "test_localize_filter_native")
    return k, n_cand, diff, [c[0] for c in cases]


def report(k, n_cand, diff, names):
    print("frames %d, v2 candidates %d" % (k, n_cand))
    ok = True
    for i, name in enumerate(names):
        d = diff[name]
        want_same = i < 2
        good = (not d) if want_same else bool(d)
        ok &= good
        print("%s %s: %d frame(s) where C++ != Python%s" % ("PASS" if good else "FAIL", name, len(d),
              " (want 0)" if want_same else " (want > 0: the defect the fix removes)"))
        for fk, a, b in d[:3]:
            print("     file frame %d: python %s / C++ %s" % (fk, a, b))
    return ok


def test_localize_filter_native():
    """In a subprocess: building the V3 detector applies --native both's parameters (ESKF15_NATIVE,
    DET_NATIVE, ...), which bind at import, once per process -- in the whole suite's one pytest process
    an earlier file has imported eskf15 and the build is (rightly) refused (2026-10-13)."""
    why = _skip_reason(None)
    if why:
        import pytest
        pytest.skip(why)
    import subprocess
    # 1717-1719: the guard fix changes the C++ there
    p = subprocess.run([sys.executable, "-s", os.path.abspath(__file__), "--start", "1690", "--frames", "60"],
                       capture_output=True, text=True, timeout=3600)
    out = p.stdout + p.stderr[-2000:]
    assert p.returncode == 0, out
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith(("PASS ", "FAIL "))]
    assert len(lines) == 3 and all(ln.startswith("PASS ") for ln in lines), out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1500, help="first file frame of 0185's camera.mkv")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--flightlogs", default=None)
    a = ap.parse_args()
    why = _skip_reason(a.flightlogs)
    if why:
        print("SKIP: " + why)
        sys.exit(0)
    k, n_cand, diff, names = run(a.start, a.frames, a.flightlogs)
    sys.exit(0 if report(k, n_cand, diff, names) and n_cand > 0 else 1)
