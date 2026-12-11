#!/usr/bin/env python3
"""Stage 4 of the C++ port: the gate detector's per-frame orchestration in C++ (--native-det on,
DET_FRAME_NATIVE; native/detector_v2/publish_v2.cpp) against the Python that flew 0185.

    python3 -s flight_client/test_detector_frame_native.py [--frames N] [--start S] [--step K]
                                                           [--flightlogs DIR] [--control]

Two GateDetectors of the class that flew (--native both, --gate-detector V1pV2, the course
profile, gollum's calibration, the 960 px tap), one with the orchestration in Python and one
with it in C++, both fed the same frames of 0185's camera.mkv in order: detect() then
observe_all(), as the vision worker does. After every frame: every field of every published
observation (floats bit for bit, arrays with their dtypes, strings, tri-states), the whole v2
list (`_v2_frame_all`, the stacked-pair rule's input) and the localize filter's frame count;
and map_fusion.Sighting.from_observation of each, field for field. The wall-clock budgets are
off (VIS_OBSERVE_BUDGET_MS, DET_V2_BUDGET_MS, DET_V2_OBSERVE_BUDGET_MS = 0), as for every
identity run.

Linux / WSL with the native modules built and gollum/0185_auto/camera.mkv under the recorded
runs' root: --flightlogs DIR, else `flightlogs:` in local.yaml (tools/localcfg.py; no environment
variable). Skips otherwise. --control flies both detectors in Python: the harness's own control.
Under pytest: 300 frames from frame 900, the root from local.yaml.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "onboard", "msp"), os.path.join(REPO, "onboard"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

sys.path.insert(0, os.path.join(REPO, "tools"))
import localcfg  # noqa: E402


def _flightlogs_arg():
    """--flightlogs DIR off this script's own command line (None under pytest, whose argv is not ours)."""
    if "pytest" in sys.modules:
        return None
    for i, x in enumerate(sys.argv[1:], 1):
        if x == "--flightlogs" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if x.startswith("--flightlogs="):
            return x.split("=", 1)[1]
    return None


RUN = os.path.join(localcfg.flightlogs(_flightlogs_arg(), required=False) or "", "gollum", "0185_auto")
MKV = os.path.join(RUN, "camera.mkv")

SKIP = None
try:
    import _gate_native  # noqa: F401
    import _gate_v2_native  # noqa: F401
    import cv2  # noqa: F401
    if not os.path.isfile(MKV):
        SKIP = "no recording: %s" % MKV
except ImportError as e:
    SKIP = str(e)
if SKIP and "pytest" in sys.modules:
    import pytest
    pytest.skip(SKIP, allow_module_level=True)

FAILS = []
DETS = []          # the two detectors of the last run (Python, C++), for a debugging session
COVER = {}         # what the run compared: observation kinds and the merge rules that fired


def _bits(x):
    x = float(x)
    return "nan" if x != x else x.hex()


def same(a, b, path):
    """'' when a and b are the same value of the same kind, else where they differ."""
    import numpy as np
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            return f"{path}: {type(a).__name__} vs {type(b).__name__}"
        if a.dtype != b.dtype or a.shape != b.shape:
            return f"{path}: {a.dtype}{a.shape} vs {b.dtype}{b.shape}"
        fa, fb = a.ravel().tolist(), b.ravel().tolist()
        for i, (x, y) in enumerate(zip(fa, fb)):
            if (_bits(x) if isinstance(x, float) else x) != (_bits(y) if isinstance(y, float) else y):
                return f"{path}[{i}]: {x!r} vs {y!r}"
        return ""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return f"{path}: {a!r} vs {b!r}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = same(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    if a is None or b is None or isinstance(a, (bool, str)) or isinstance(b, (bool, str)):
        return "" if (a == b and type(a) is type(b)) else f"{path}: {a!r} vs {b!r}"
    if isinstance(a, float) or isinstance(b, float):
        if type(a) is not type(b):
            return f"{path}: {type(a).__name__} {a!r} vs {type(b).__name__} {b!r}"
        return "" if _bits(a) == _bits(b) else f"{path}: {a!r} vs {b!r}"
    return "" if (a == b and type(a) is type(b)) else f"{path}: {a!r} ({type(a).__name__}) vs {b!r} ({type(b).__name__})"


def obs_fields(o):
    import dataclasses
    return {f.name: getattr(o, f.name) for f in dataclasses.fields(o)}


def compare_obs(la, lb, what, frame):
    if len(la) != len(lb):
        FAILS.append(f"frame {frame} {what}: {len(la)} vs {len(lb)} observations")
        return
    for i, (a, b) in enumerate(zip(la, lb)):
        fa, fb = obs_fields(a), obs_fields(b)
        for k in fa:
            d = same(fa[k], fb[k], f"frame {frame} {what}[{i}].{k}")
            if d:
                FAILS.append(d)
                return
        ga, gb = getattr(a, "_v2_gc", None), getattr(b, "_v2_gc", None)
        if (ga is None) != (gb is None):
            FAILS.append(f"frame {frame} {what}[{i}]._v2_gc: {ga!r} vs {gb!r}")


def compare_sightings(la, lb, frame):
    import map_fusion
    for i, (a, b) in enumerate(zip(la, lb)):
        sa = map_fusion.Sighting.from_observation(a, 1.0, frame=frame, det=i)
        sb = map_fusion.Sighting.from_observation(b, 1.0, frame=frame, det=i)
        for k in map_fusion.Sighting.__slots__:
            d = same(getattr(sa, k), getattr(sb, k), f"frame {frame} sighting[{i}].{k}")
            if d:
                FAILS.append(d)
                return


def run(frames=400, start=0, step=1, control=False, gate_detector="V1pV2", upright_rp=None, extra_params=None):
    import params
    # extra_params: stress values (--param NAME=VALUE), set before the preset so an explicit value beats it
    params.override(dict({"DET_CALIB_FRAME_W": 960.0}, **(extra_params or {})), "test_detector_frame_native: the tap")
    from seqlib.args import parse_args
    import cv2
    import numpy as np
    seq = parse_args(["--drone", "gollum", "--profile", "course_0185", "--camera", "off", "--native", "both",
                      "--native-cuda", "allow", "--gate-detector", gate_detector]
                     + (["--gate-upright", "level"] if upright_rp is not None else []))
    # the budgets off AFTER the parse, over every layer it applies (tools/replay/run.py BUDGETS_OFF)
    params.override({"VIS_OBSERVE_BUDGET_MS": 0.0, "DET_V2_BUDGET_MS": 0.0, "DET_V2_OBSERVE_BUDGET_MS": 0.0},
                    "test_detector_frame_native: budgets off")
    import gate_hold
    from seqlib.geometry import gate_range_window
    r_min, r_max = gate_range_window(seq)
    meas = gate_hold.GateMeasurement(seq.gate_range_m, min_area_px=seq.gate_min_area_px,
                                     range_min_m=r_min, range_max_m=r_max)
    gd, det_py = meas._detector()
    det_cc = gd.GateDetector(backend="hsv")
    det_py._frame_native = False
    DETS[:] = [det_py, det_cc]
    # control (--control): both in Python -- the harness's own control (it must pass)
    det_cc._frame_native = not control
    # Each detector its own v2 core: the core carries state from frame to frame (the corner
    # extractor's EdgeBias), and the vision worker has ONE detector calling it once a frame. Two
    # detectors on one cached core would advance it twice a frame, which no flight does.
    import gate_v2_native as v2n
    cores = {id(det_py): {}, id(det_cc): {}}

    def flown(lst):
        return [o for o in lst if not (gd._v3_chroma(o) or gd._v3_union(o) or gd._v3_cref(o))]

    # --upright-rp: every frame levelled with this one attitude (--gate-upright level), both sides
    up = None if upright_rp is None else gd.upright_for(math.radians(upright_rp[0]), math.radians(upright_rp[1]))
    if upright_rp is not None:
        assert up is not None, "--gate-upright level did not reach gate_detector (DET_GATE_UPRIGHT)"

    def frame_of(det, img):
        v2n._CORES = cores[id(det)]
        return det.observe_all([d for d in det.detect(img, **gd._ukw(up)) if d.label == gd.GATE_LABEL], img_bgr=img,
                               **gd._ukw(up))
    assert gd.detector_mode() == "V1pV2", gd.detector_mode()
    cap = cv2.VideoCapture(MKV)
    # decoded IN ORDER to `start`, never seeked: CAP_PROP_POS_FRAMES on this mkv lands on frame 0
    # (measured 2026-10-13: --start 0/1000/2000/3000/4000 compared the same 1000 frames; D-45)
    for _ in range(start):
        if not cap.grab():
            break
    idx, n, n_obs, n_v2 = start, 0, 0, 0
    while n < frames:
        ok, frame = cap.read()
        if not ok:
            break
        if (idx - start) % step == 0:
            img = np.ascontiguousarray(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR))
            oa = frame_of(det_py, img)
            ob = frame_of(det_cc, img)
            compare_obs(oa, ob, "observe_all", idx)
            # the FLOWN v2 candidates (the demotion rules' input): the Python orchestration's
            # _v2_frame_all holds only those, the C++ frame's also the V3 arms' own candidates
            # (chroma, union, cref), which reach the comparison through observe_all when published
            compare_obs(flown(getattr(det_py, "_v2_frame_all", [])), flown(getattr(det_cc, "_v2_frame_all", [])),
                        "_v2_frame_all", idx)
            if det_py._v2_filter_k != det_cc._v2_filter_k:
                FAILS.append(f"frame {idx}: _v2_filter_k {det_py._v2_filter_k} vs {det_cc._v2_filter_k}")
            compare_sightings(oa, ob, idx)
            if FAILS:
                break
            n += 1
            n_obs += len(oa)
            for o in oa:
                m = str(o.method)
                kind = ("v2" if m.startswith("v2") else "partial" if m.endswith("+partial") else "classical")
                COVER[kind] = COVER.get(kind, 0) + 1
                why = str(getattr(o, "localize_reason", None) or "")
                for tag in ("far ", "stacked pair", "tall blob", "partial range sigma"):
                    if why.startswith(tag):
                        COVER[tag.strip()] = COVER.get(tag.strip(), 0) + 1
            n_v2 += len(getattr(det_py, "_v2_frame_all", []))
        idx += 1
    return n, n_obs, n_v2


def test_frames():
    """In a subprocess, like test_frames_v3: the harness applies --native both and the 960 px tap, which
    bind at import, once per process -- in the whole suite's one pytest process an earlier file has
    imported camera_model and the override is (rightly) refused (failed there since before 2026-10-13)."""
    import subprocess
    p = subprocess.run([sys.executable, "-s", os.path.abspath(__file__), "--frames", "300", "--start", "900"],
                       capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0 and "ALL SAME" in p.stdout and "300 frames from 900" in p.stdout, \
        p.stdout[-2000:] + p.stderr[-2000:]


def test_frames_v3():
    """--gate-detector V3 (flight_client/detector_presets.py): the Python orchestration the board's worker
    runs (--native-det off) against the C++ frame (--native-det on, the ROS node's), every field, with
    the V3 arms on. In a subprocess: the parameters bind at import, once per process."""
    import subprocess
    # 900-1199: the default span; 4416-4435: file frame 4426, where a V3 chroma candidate made the C++
    # frame's tall-blob rule demote a classical fit the Python's did not ('tall blob: unresolved' vs
    # 'far 69m >18m') until frame_v2.cpp read the flown candidates only (2026-10-13)
    for start, n in ((900, 300), (4416, 20)):
        p = subprocess.run([sys.executable, "-s", os.path.abspath(__file__), "--frames", str(n), "--start", str(start),
                            "--gate-detector", "V3"], capture_output=True, text=True, timeout=3600)
        assert p.returncode == 0 and "ALL SAME" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]


def test_frames_levelled():
    """--gate-upright level: the same comparison with every frame levelled by one steep attitude (roll
    15, pitch -30 deg), so the levelled tests decide differently from the flown ones on most fits:
    the C++ frame and the Python orchestration must still agree on every field, V1pV2 and V3."""
    import subprocess
    for det in ("V1pV2", "V3"):
        p = subprocess.run([sys.executable, "-s", os.path.abspath(__file__), "--frames", "200", "--start", "900",
                            "--gate-detector", det, "--upright-rp", "15,-30"], capture_output=True, text=True,
                           timeout=3600)
        assert p.returncode == 0 and "ALL SAME" in p.stdout, (det, p.stdout[-2000:] + p.stderr[-2000:])


if __name__ == "__main__":
    if SKIP:
        print(f"SKIP: {SKIP}")
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--flightlogs", default=None, help="the recorded runs' root (else local.yaml's flightlogs:)")
    ap.add_argument("--control", action="store_true", help="both detectors in Python: the harness's own control")
    ap.add_argument("--gate-detector", default="V1pV2", help="V1pV2 (what flew 0185) or V3 (its preset's arms on)")
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                    help="a parameter value set before the detector is built (a stress value for an arm); repeatable")
    ap.add_argument("--upright-rp", default=None,
                    help="ROLL,PITCH deg: --gate-upright level with every frame levelled by this attitude")
    a = ap.parse_args()
    rp = None if a.upright_rp is None else tuple(float(x) for x in a.upright_rp.split(","))
    import json as _json
    extra = {k: _json.loads(v) for k, v in (x.split("=", 1) for x in a.param)}
    n, n_obs, n_v2 = run(a.frames, a.start, a.step, control=a.control, gate_detector=a.gate_detector, upright_rp=rp,
                         extra_params=extra)
    print(f"{n} frames from {a.start} step {a.step}: {n_obs} published observations, {n_v2} v2 observations")
    print("compared: " + ", ".join(f"{k} {v}" for k, v in sorted(COVER.items())))
    if FAILS:
        print("FAIL\n" + "\n".join(FAILS[:20]))
        sys.exit(1)
    print("ALL SAME")
