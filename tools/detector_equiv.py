#!/usr/bin/env python3
"""Run the board's detector path over recorded frames and dump every observation, for a diff.

    python tools/detector_equiv.py RUN_DIR --out obs.jsonl [--frames 300] [--start 0] [--step 1]
                                   [-- start_sequence options: --native off|both --gate-detector ...]

The gate for a change that must not move the vision path (2026-09-24, the env -> params move):
the same frames of the same recording, through the same configuration, on two trees, must give
byte-identical observations. This script does what the vision worker does per frame
(onboard/vision_proc.py item_for, map mode): the run's configuration through
seqlib.args.parse_args (so the tree's own mechanism -- the environment on main, params on the
params-yaml branch -- carries it), the frame scaled to the tap width the board uses,
gate_hold.GateMeasurement's detector pair, detect() then observe_all(), and one JSON line per
frame with every field of every observation. `diff a.jsonl b.jsonl` is the comparison.

Frames come from RUN_DIR/camera.mkv decoded with OpenCV and scaled to 960x540 with bilinear
interpolation (the board's tap is GStreamer's videoscale at that size; both trees see the same
pixels, which is what an equivalence needs). Needs cv2, numpy, yaml; the C++ modules for
--native both.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)


def _plain(v):
    """JSON-able copy of an observation field: numbers rounded to 9 significant digits so a
    platform's last-bit noise is not a difference, arrays as lists, the rest as repr."""
    import numpy as np
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return f if not math.isfinite(f) else float("%.9g" % f)
    if isinstance(v, np.ndarray):
        return [_plain(x) for x in v.tolist()]
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in sorted(v.items())}
    return repr(v)


def _fields(o):
    """Every public field of an observation, whatever its class (dataclass, __slots__, dict)."""
    import dataclasses
    if dataclasses.is_dataclass(o):
        return {f.name: getattr(o, f.name) for f in dataclasses.fields(o)}
    if hasattr(o, "__slots__"):
        return {k: getattr(o, k, None) for k in o.__slots__}
    if hasattr(o, "__dict__"):
        return dict(vars(o))
    return {"value": o}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="a run directory with camera.mkv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--tap-width", type=int, default=960)
    ap.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                    help="a parameter override (params.override) applied BEFORE anything reads it; e.g. "
                         "DET_V2_BUDGET_MS=0 takes the wall-clock budgets out of an equivalence run")
    a, rest = ap.parse_known_args()          # everything this parser does not know is start_sequence's
    seq_argv = [t for t in rest if t != "--"]
    overrides = dict(kv.split("=", 1) for kv in a.param)
    if overrides:
        # params.override only. Until 2026-10-02 this fell back to os.environ on a tree without
        # params.py (the pre-2026-09-21 revisions, which read their tunables from the environment):
        # the reference is what flew 0185, a params tree, and nothing here touches the environment.
        import params
        params.override(overrides, "cli --param")

    tap_w = a.tap_width
    tap_h = int(round(tap_w * 9 / 16))
    # This process IS the worker: camera_model must scale the intrinsics to the tap, and it reads
    # that ONCE, at its import -- which parse_args below triggers. So the tap width goes in first
    # (start_sequence ships it to the real worker in the spawn config). The params tree refuses
    # the other order, by design.
    import params
    params.override({"DET_CALIB_FRAME_W": float(tap_w)}, "derived: --gate-tap-width")
    # 1. the configuration, the tree's own way (parse_args applies the params layers; the drone
    #    name, the mode and the native switches with it)
    from seqlib.args import parse_args
    seq = parse_args(["--drone", "gollum", "--profile", "course_0185", "--camera", "off"] + seq_argv)

    # 2. the detector pair the worker builds (vision_proc.worker, map mode)
    import cv2
    import gate_hold
    from seqlib.geometry import gate_range_window
    r_min, r_max = gate_range_window(seq)
    meas = gate_hold.GateMeasurement(seq.gate_range_m, min_area_px=seq.gate_min_area_px,
                                     range_min_m=r_min, range_max_m=r_max)
    gd, map_det = meas._detector()
    banner = "mode %s, native %s, verified_only %s, tap %dx%d, range window %.2f-%.2f m" % (
        gd.detector_mode(), seq.native, getattr(gd, "DET_VERIFIED_ONLY", None), tap_w, tap_h, r_min, r_max)
    print(banner)

    # 3. the frames
    cap = cv2.VideoCapture(os.path.join(a.run, "camera.mkv"))
    if not cap.isOpened():
        sys.exit("cannot open %s" % os.path.join(a.run, "camera.mkv"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.start)
    n_done, n_obs, idx = 0, 0, a.start
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"banner": banner, "start": a.start, "step": a.step}) + "\n")
        while n_done < a.frames:
            ok, frame = cap.read()
            if not ok:
                break
            if (idx - a.start) % a.step == 0:
                img = cv2.resize(frame, (tap_w, tap_h), interpolation=cv2.INTER_LINEAR)
                img = __import__("numpy").ascontiguousarray(img)
                dets = [d for d in map_det.detect(img) if d.label == gd.GATE_LABEL]
                obs = map_det.observe_all(dets, img_bgr=img)
                rows = [{k: _plain(v) for k, v in sorted(_fields(o).items())} for o in obs]
                f.write(json.dumps({"frame": idx, "n_det": len(dets), "obs": rows}, sort_keys=True) + "\n")
                n_done += 1
                n_obs += len(rows)
            idx += 1
    print("%d frames, %d observations -> %s" % (n_done, n_obs, a.out))


if __name__ == "__main__":
    main()
