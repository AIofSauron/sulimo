#!/usr/bin/env python3
"""The ROS detector node's per-frame driver (native/detector_v2/frame_driver.cpp, gv2::FrameDriver)
against the detector that flew 0185.

    python3 -s flight_client/test_frame_driver_native.py [--frames N] [--start S] [--step K]
                                                         [--flightlogs DIR] [--param KEY=VAL ...]

--param sets a detector parameter on both sides before anything binds (the V3 candidate's arms:
--param DET_V3_PARTIAL_DIM=1 ...). Until 2026-12-08 --variant read a stored image variant of 0185 with
tools/learned/augment/variant_io, and a pytest case ran the V3 candidate on 0185~inA with it: both are at the tag
archive/pq2-full-research, with tools/learned.

The reference is the vision worker's map-mode frame (onboard/vision_proc.py): the flown
GateDetector class (--native both, --native-det on, --gate-detector V1pV2, the course profile,
gollum's calibration, the 960 px tap), detect() then observe_all(), then
map_fusion.Sighting.from_observation of each published observation. The driver is given the
same frames of 0185's camera.mkv in order and nothing else: its configuration is
tools/ros2/vision_cfg.build()'s dictionary, taken through JSON as the bundle carries it. After
every frame: the number of sightings and every field of each (floats bit for bit), and the
localize filter's frame count. The wall-clock budgets are off, as for every identity run.

Linux / WSL with the native modules built and gollum/0185_auto/camera.mkv under the recorded
runs' root: --flightlogs DIR, else `flightlogs:` in local.yaml (tools/localcfg.py). Skips
otherwise. Under pytest: 300 frames from frame 900.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "onboard", "msp"), os.path.join(REPO, "onboard"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))
import localcfg  # noqa: E402


def _flightlogs_arg():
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
    import _gate_v2_native
    import cv2  # noqa: F401
    if not hasattr(_gate_v2_native, "FrameDriver"):
        SKIP = "_gate_v2_native has no FrameDriver: native/build.sh detector_v2"
    elif not os.path.isfile(MKV):
        SKIP = "no recording: %s" % MKV
except ImportError as e:
    SKIP = str(e)
if SKIP and "pytest" in sys.modules:
    import pytest
    pytest.skip(SKIP, allow_module_level=True)

FAILS = []
COVER = {}


def _bits(x):
    x = float(x)
    return "nan" if x != x else x.hex()


def _unplain(x):
    """The bundle's JSON back to values: YAML's .inf / .nan are floats to the node."""
    if isinstance(x, dict):
        return {k: _unplain(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_unplain(v) for v in x]
    if x in (".nan", ".inf", "-.inf"):
        return float(x.replace(".", ""))
    return x


def compare(py, cc, frame):
    """py: [map_fusion.Sighting]; cc: the driver's tuples."""
    if len(py) != len(cc):
        FAILS.append(f"frame {frame}: {len(py)} sightings vs {len(cc)}")
        return
    for i, (s, t) in enumerate(zip(py, cc)):
        pos, normal, trusted, sigma, reproj, area, method, opening = t
        where = f"frame {frame} sighting[{i}]"
        checks = [("pos_body", [_bits(v) for v in s.pos_body], [_bits(v) for v in pos]),
                  ("normal_body", None if s.normal_body is None else [_bits(v) for v in s.normal_body],
                   None if normal is None else [_bits(v) for v in normal]),
                  ("range_trusted", s.range_trusted, trusted),
                  ("range_sigma_m", None if s.range_sigma_m is None else _bits(s.range_sigma_m),
                   None if sigma is None else _bits(sigma)),
                  ("reproj_px", _bits(s.reproj_px), _bits(reproj)), ("area_px", _bits(s.area_px), _bits(area)),
                  ("method", s.method, method), ("opening_center", s.opening_center, opening)]
        for name, a, b in checks:
            if a != b:
                FAILS.append(f"{where}.{name}: {a!r} vs {b!r} ({s.method})")
                return


def racing_hint(idx):
    """DET_RS_CORRECT's per-frame motion for the identity run: rates and a speed of 0185's path at
    ~20x (up to ~10 rad/s, 25-30 m/s), varied frame by frame so every sighting moves differently. Not
    a flight's: the test is that both sides move each sighting the same way."""
    import math
    a = 0.37 * idx
    return (float(idx), (1.5 * math.sin(a), 4.0 * math.cos(1.3 * a), 9.0 * math.sin(0.7 * a + 0.4)),
            (27.0 + 3.0 * math.sin(a), 2.0 * math.cos(a), -1.0 + 0.5 * math.sin(2.0 * a)), "test")


def run(frames=400, start=0, step=1, over=None, hint_fn=None):
    import params
    params.override({"DET_CALIB_FRAME_W": 960.0}, "test_frame_driver_native: the tap")
    if over:
        params.override(dict(over), "test_frame_driver_native: --param")
    if hint_fn is not None:
        params.override({"DET_RS_CORRECT": True}, "test_frame_driver_native: --rolling-shutter")
    from seqlib.args import parse_args
    import cv2
    import numpy as np
    seq = parse_args(["--drone", "gollum", "--profile", "course_0185", "--camera", "off", "--native", "both",
                      "--native-cuda", "allow"])
    params.override({"VIS_OBSERVE_BUDGET_MS": 0.0, "DET_V2_BUDGET_MS": 0.0, "DET_V2_OBSERVE_BUDGET_MS": 0.0},
                    "test_frame_driver_native: budgets off")
    import gate_hold
    import map_fusion
    import vision_cfg
    from seqlib.geometry import gate_range_window
    r_min, r_max = gate_range_window(seq)
    meas = gate_hold.GateMeasurement(seq.gate_range_m, min_area_px=seq.gate_min_area_px,
                                     range_min_m=r_min, range_max_m=r_max)
    gd, det = meas._detector()
    det._frame_native = True                 # --native-det on: what the worker flies
    assert gd.detector_mode() == "V1pV2", gd.detector_mode()
    cfg = _unplain(json.loads(json.dumps(vision_cfg.plain(vision_cfg.build(det)))))
    drv = _gate_v2_native.FrameDriver(cfg)
    cap = cv2.VideoCapture(MKV)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    read = cap.read
    idx, n, n_s = start, 0, 0
    while n < frames:
        ok, frame = read()
        if not ok:
            break
        if (idx - start) % step == 0:
            img = np.ascontiguousarray(frame if frame.shape[1] == 960 else
                                       cv2.resize(frame, (960, 540), interpolation=cv2.INTER_LINEAR))
            obs = det.observe_all([d for d in det.detect(img) if d.label == gd.GATE_LABEL], img_bgr=img)
            hint = None if hint_fn is None else hint_fn(idx)
            if hint is not None:                 # the worker's map-mode step (vision_proc.item_for)
                obs = det.rs_correct(obs, hint, img.shape)
            py = [map_fusion.Sighting.from_observation(o, 1.0, frame=n, det=i) for i, o in enumerate(obs)]
            cc, _n_cand, filter_k = drv.frame(img, hint)
            compare(py, cc, idx)
            if det._v2_filter_k != filter_k:
                FAILS.append(f"frame {idx}: the filter's frame count {det._v2_filter_k} vs {filter_k}")
            if FAILS:
                break
            n += 1
            n_s += len(py)
            for s in py:
                m = s.method
                kind = "v2" if m.startswith("v2") else "partial" if m.endswith("+partial") else "classical"
                COVER[kind] = COVER.get(kind, 0) + 1
                if not s.range_trusted:
                    COVER["bearing-only"] = COVER.get("bearing-only", 0) + 1
                if s.normal_body is not None:
                    COVER["with a normal"] = COVER.get("with a normal", 0) + 1
        idx += 1
    COVER["judge on the detect core"] = int(bool(cfg["judge_shares_detect"]))
    return n, n_s


def test_frames():
    """In a subprocess: the harness applies --native both, which binds at import, once per process -- in
    the whole suite's one pytest process an earlier file has imported eskf15 and the build is (rightly)
    refused (failed there since before 2026-10-13)."""
    import subprocess
    p = subprocess.run([sys.executable, "-s", os.path.abspath(__file__), "--frames", "300", "--start", "900"],
                       capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0 and "ALL SAME" in p.stdout and "300 frames from 900" in p.stdout, \
        p.stdout[-2000:] + p.stderr[-2000:]


def test_frames_rolling_shutter():
    """DET_RS_CORRECT: the driver's correction (frame_driver.cpp rs_apply) against the worker's
    (gate_detector.GateDetector.rs_correct, the C++ kernels under it), in a fresh interpreter (the
    switch is read when the driver's configuration is built)."""
    import subprocess
    args = [sys.executable, "-s", os.path.abspath(__file__), "--start", "900", "--frames", "200", "--rolling-shutter"]
    p = subprocess.run(args, capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0 and "ALL SAME" in p.stdout, p.stdout[-2000:] + p.stderr[-2000:]
    moved = int(p.stdout.split("moved by the correction: ")[1].split()[0])
    assert moved > 300, p.stdout[-800:]                  # every sighting of 200 frames of the course (~2 a frame)


if __name__ == "__main__":
    if SKIP:
        print(f"SKIP: {SKIP}")
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--flightlogs", default=None, help="the recorded runs' root (else local.yaml's flightlogs:)")
    ap.add_argument("--param", action="append", default=[], help="KEY=VAL, a detector parameter for both sides")
    ap.add_argument("--rolling-shutter", action="store_true",
                    help="DET_RS_CORRECT on both sides with racing_hint's motion per frame")
    a = ap.parse_args()
    over = {}
    for kv in a.param:
        k, v = kv.split("=", 1)
        over[k] = __import__("yaml").safe_load(v)
    n, n_s = run(a.frames, a.start, a.step, over=over, hint_fn=racing_hint if a.rolling_shutter else None)
    print(f"{n} frames from {a.start} step {a.step}: {n_s} sightings")
    if a.rolling_shutter:
        import gate_detector as _gd
        print("moved by the correction: %d (%d with a pose, %d as a point)"
              % (_gd.VIS_OBSERVE_STATS.get("rs_pose", 0) + _gd.VIS_OBSERVE_STATS.get("rs_point", 0),
                 _gd.VIS_OBSERVE_STATS.get("rs_pose", 0), _gd.VIS_OBSERVE_STATS.get("rs_point", 0)))
    print("compared: " + ", ".join(f"{k} {v}" for k, v in sorted(COVER.items())))
    if FAILS:
        print("FAIL\n" + "\n".join(FAILS[:20]))
        sys.exit(1)
    print("ALL SAME")
