#!/usr/bin/env python3
"""One closed-loop Gazebo flight in numbers: what the camera stage's on/off comparison reads
(docs/architecture/ros2.md "The camera stage").

    python3 -s tools/ros2/closed_loop_summary.py RUN_DIR [RUN_DIR ...] [--json OUT]

RUN_DIR is the logger node's run directory with its csv/ (tools/ros2/bag_to_csv.py --all writes
the ros_*.csv beside the log's own). Read in COURSE (the phase's first record to the next phase's):

  fixes/s        accepted map fixes (mapgate.csv `accepted`) a second
  sightings      the detector's frames a second and its ms (ros_vision_sightings.csv)
  estimate       est.csv against /sim/truth (ros_sim_truth.csv, interpolated to each estimate's
                 time): horizontal and vertical error, median / 95th percentile / largest
  progress       the arc length reached (course.csv `s`), the crossing counter (course.csv
                 `crossing`, course_progress's), the nose's handoffs (events `yaw_gate`), strikes,
                 how COURSE ended (the next phase line)
  camera         frames a second relayed and the stamp-to-handoff latency (camera_frame.csv)
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

PHASE = re.compile(r"^\s*(\d+\.\d+)\s+phase\s+(\S+)(.*)$")
EVENT = re.compile(r"^\s*(\d+\.\d+)\s+(\S+)\s+(.*)$")


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def vec(s):
    return np.array([float(x) for x in s.replace("[", " ").replace("]", " ").replace(",", " ").split()], float)


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else float("nan")


def summary(run):
    ev = open(os.path.join(run, "events.txt"), encoding="utf-8", errors="replace").read().splitlines()
    phases = [(float(m.group(1)), m.group(2), m.group(3).strip()) for m in map(PHASE.match, ev) if m]
    t0 = t1 = None
    end = ""
    for i, (t, name, _rest) in enumerate(phases):
        if name == "COURSE" and t0 is None:
            t0 = t
            if i + 1 < len(phases):
                t1, end = phases[i + 1][0], f"{phases[i + 1][1]} {phases[i + 1][2]}".strip()
    if t0 is None:
        return dict(run=run, error="no COURSE phase")
    if t1 is None:
        t1 = phases[-1][0] if phases else t0
    dur = t1 - t0
    ce = os.path.join(run, "csv")
    out = dict(run=os.path.basename(run.rstrip("/")), course_s=round(dur, 1), course_end=end)
    # fixes
    mg = rows(os.path.join(ce, "mapgate.csv"))
    acc = [r for r in mg if t0 <= float(r["t_mono_s"]) <= t1 and r["accepted"] == "1"]
    out["fixes_per_s"] = round(len(acc) / dur, 2) if dur > 0 else None
    out["fixes_ranged_per_s"] = round(sum(1 for r in acc if r["bearing"] == "0") / dur, 2) if dur > 0 else None
    # the detector
    vs = [r for r in rows(os.path.join(ce, "ros_vision_sightings.csv")) if t0 <= float(r["t_mono_s"]) <= t1]
    det = np.array([float(r["det_ms"]) for r in vs])
    out["detector_frames_per_s"] = round(len(vs) / dur, 2) if dur > 0 else None
    out["detector_ms_median"] = round(q(det, 0.5), 1)
    out["detector_ms_p95"] = round(q(det, 0.95), 1)
    # the estimate against the truth
    tr = rows(os.path.join(ce, "ros_sim_truth.csv"))
    tt = np.array([float(r["header.stamp.sec"]) + 1e-9 * float(r["header.stamp.nanosec"]) for r in tr])
    tp = np.array([vec(r["p"]) for r in tr]) if tr else np.zeros((0, 3))
    es = [r for r in rows(os.path.join(ce, "est.csv")) if t0 <= float(r["t_mono_s"]) <= t1]
    if es and len(tt) > 1:
        te = np.array([float(r["t_mono_s"]) for r in es])
        pe = np.array([[float(r["px"]), float(r["py"]), float(r["pz"])] for r in es])
        o = np.argsort(tt)
        pt = np.stack([np.interp(te, tt[o], tp[o, k]) for k in range(3)], 1)
        eh = np.hypot(pe[:, 0] - pt[:, 0], pe[:, 1] - pt[:, 1])
        ev_ = np.abs(pe[:, 2] - pt[:, 2])
        out["est_h_m"] = [round(q(eh, 0.5), 3), round(q(eh, 0.95), 3), round(float(eh.max()), 3)]
        out["est_v_m"] = [round(q(ev_, 0.5), 3), round(q(ev_, 0.95), 3), round(float(ev_.max()), 3)]
    # progress
    co = [r for r in rows(os.path.join(ce, "course.csv")) if t0 <= float(r["t_mono_s"]) <= t1]
    if co:
        out["s_max_m"] = round(max(float(r["s"]) for r in co), 1)
        cr = [int(float(r["crossing"])) for r in co if r["crossing"] not in ("", "nan")]
        out["crossings_counted"] = max(cr) if cr else None
        out["cross_track_max_m"] = round(max(abs(float(r["cross_track"])) for r in co), 3)
    evs = [m for m in map(EVENT.match, ev) if m]
    out["nose_handoffs"] = sum(1 for m in evs if m.group(2) == "yaw_gate")
    out["strikes"] = [m.group(3) for m in evs if m.group(2) == "strike"]
    # the camera
    cf = [r for r in rows(os.path.join(ce, "camera_frame.csv")) if t0 <= float(r["t_mono_s"]) <= t1]
    if cf:
        lat = np.array([float(r["latency_ms"]) for r in cf])
        out["camera_frames_per_s"] = round(len(cf) / dur, 2)
        out["camera_latency_ms"] = [round(q(lat, 0.5), 1), round(q(lat, 0.95), 1)]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = [summary(r) for r in a.runs]
    for r in res:
        print(json.dumps(r))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
