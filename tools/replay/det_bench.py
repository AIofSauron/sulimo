#!/usr/bin/env python3
"""The detector's per-frame cost, one --gate-detector against another, on a recorded run's frames.

    python3 -s tools/replay/det_bench.py gollum/0185_auto                       V1pV2 vs V3, 600 frames
    python3 -s tools/replay/det_bench.py gollum/0185_auto --frames 1200 --start 1500 --rounds 3
    python3 -s tools/replay/det_bench.py ~/flightlogs/0185_auto --orchestration both --board-budgets
    python3 -s tools/replay/det_bench.py gollum/0185_auto --configs V1pV2,V3,V3+DET_V3_SEG_CHROMA=0

ON THE BOARD (the number docs/V3_CANDIDATE.md section 10 says the Orin owes): copy the run's
camera.mkv, flight.aigplog and meta.json to ~/flightlogs/0185_auto, then, with nothing else on the
CPU (no start_sequence, no live view) and the power mode stated (`sudo nvpmodel -q`):

    cd ~ && python3 -s tools/replay/det_bench.py ~/flightlogs/0185_auto --drone gollum --rounds 3

Each config runs in a FRESH interpreter (the detector binds its parameters at import), on the same
frames decoded in order, and the rounds alternate the configs (A B A B ...) so a drift in clock or
temperature falls on both. Timed: the vision worker's map-mode frame, `observe_all(detect(img))`
(onboard/vision_proc.item_for) -- not the decode, not the 960 px resize, not map_fusion. The
detector is built as tools/replay/v1pv2_frames.py builds it (the course profile, --native both, the
run's calibration, the 960 px tap).

  --orchestration python   the worker's default on the board (--native-det off): observe_all's
                           Python V1pV2 branch over the C++ stages          [default]
  --orchestration cpp      --native-det on: the whole V1pV2 frame in C++ (what the ROS node runs)
  --orchestration both     each config both ways
  --board-budgets          keep the course profile's wall-clock budgets (DET_V2_BUDGET_MS 30, ...);
                           default: off, as every identity run (the V3 arms' whole cost shows)

Not timed: DET_V2_PIPELINE's two-thread overlap (the worker's segmentation of frame k+1 while frame
k's corners run). This is the serial per-frame cost; relative numbers are what it is for.
Prints p50 / p90 / p99 / mean per config and each against the first. No pyarrow, no output files.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

CHILD = r'''
import json, os, sys, time
sys.path[:0] = %(paths)r
import v1pv2_frames as vf
import params
run_dir, drone, mode, orch, start, n, warm, budgets = %(args)r
calib = vf.calibration_for(drone, vf.run_number(run_dir))
mode, _, extra = mode.partition("+")             # "V3+DET_V3_SEG_CHROMA=0": a config with explicit params
if extra:
    params.override(params.parse_assignments(extra.split("+")), "det_bench: " + extra)
gd, det, a = vf.build_detector(drone, calib, mode)
if budgets:
    params.override({"DET_V2_BUDGET_MS": 30.0, "DET_V2_OBSERVE_BUDGET_MS": 35.0, "VIS_OBSERVE_BUDGET_MS": 30.0},
                    "det_bench: the course profile's budgets")
det._frame_native = (orch == "cpp")
import cv2, numpy as np
ms = []
for k, img in vf.frames_from_mkv(os.path.join(run_dir, "camera.mkv"), list(range(start, start + n + warm))):
    if img.shape[1] != vf.TAP_W:
        img = cv2.resize(img, (vf.TAP_W, vf.TAP_H), interpolation=cv2.INTER_LINEAR)
    img = np.ascontiguousarray(img)
    t0 = time.perf_counter()
    det.observe_all([d for d in det.detect(img) if d.label == gd.GATE_LABEL], img_bgr=img)
    ms.append(1e3 * (time.perf_counter() - t0))
import gate_v2_native as v2n
print(json.dumps({"ms": ms[warm:], "gpu": v2n.gpu_status(), "cv2_threads": cv2.getNumThreads(),
                  "mode": gd.detector_mode()}))
'''


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * q / 100.0
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the run directory, or DRONE/RUN under the recorded runs' root")
    ap.add_argument("--flightlogs", help="the recorded runs' root (else local.yaml's flightlogs:)")
    ap.add_argument("--drone", help="default: the run directory's parent")
    ap.add_argument("--configs", default="V1pV2,V3",
                    help="--gate-detector names, comma-separated (first = reference); NAME+KEY=VAL[+KEY=VAL] adds "
                         "explicit parameters, which beat a preset's (V3+DET_V3_SEG_CHROMA=0: V3 without the chroma arm)")
    ap.add_argument("--orchestration", choices=("python", "cpp", "both"), default="python")
    ap.add_argument("--start", type=int, default=1500, help="first file frame (default 1500: in flight)")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--warmup", type=int, default=20, help="frames run before the timed ones, per process")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--board-budgets", action="store_true")
    a = ap.parse_args()
    run_dir = a.run
    if not os.path.isdir(run_dir):
        sys.path.insert(0, os.path.join(REPO, "tools"))
        import localcfg
        run_dir = os.path.join(localcfg.flightlogs(a.flightlogs), a.run)
    run_dir = os.path.abspath(os.path.expanduser(run_dir))
    drone = a.drone or os.path.basename(os.path.dirname(run_dir))
    paths = [os.path.join(REPO, p) for p in ("onboard/msp", "onboard", "flight_client", "tools/replay", "tools")]
    configs = [c.strip() for c in a.configs.split(",") if c.strip()]
    orchs = ("python", "cpp") if a.orchestration == "both" else (a.orchestration,)
    res = {}
    for r in range(a.rounds):
        order = configs if r % 2 == 0 else configs[::-1]
        for orch in orchs:
            for c in order:
                code = CHILD % dict(paths=paths, args=[run_dir, drone, c, orch, a.start, a.frames, a.warmup,
                                                       a.board_budgets])
                p = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True, cwd=REPO)
                lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
                if p.returncode != 0 or not lines:
                    raise SystemExit("%s (%s): exit %d\n%s" % (c, orch, p.returncode, p.stderr[-3000:]))
                d = json.loads(lines[-1])
                res.setdefault((orch, c), []).extend(d["ms"])
                print("round %d %-6s %-8s %d frames, p50 %.2f ms  (%s, cv2 threads %d, mode %s)"
                      % (r + 1, orch, c, len(d["ms"]), pct(d["ms"], 50), d["gpu"], d["cv2_threads"], d["mode"]),
                      flush=True)
    print()
    print("frames %d..%d of %s, %d round(s), budgets %s" % (a.start, a.start + a.frames - 1, run_dir, a.rounds,
                                                            "the course profile's" if a.board_budgets else "off"))
    print("| orchestration | config | p50 ms | p90 ms | p99 ms | mean ms | p50 vs %s | mean vs %s |" % (configs[0], configs[0]))
    print("|---|---|---|---|---|---|---|---|")
    for orch in orchs:
        ref = res[(orch, configs[0])]
        for c in configs:
            xs = res[(orch, c)]
            m, mr = sum(xs) / len(xs), sum(ref) / len(ref)
            print("| %s | %s | %.2f | %.2f | %.2f | %.2f | x%.3f (%+.2f ms) | x%.3f |"
                  % (orch, c, pct(xs, 50), pct(xs, 90), pct(xs, 99), m, pct(xs, 50) / pct(ref, 50),
                     pct(xs, 50) - pct(ref, 50), m / mr))
    return 0


if __name__ == "__main__":
    sys.exit(main())
