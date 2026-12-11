#!/usr/bin/env python3
"""probe_clip.py -- the canned clip mode_probe times the detectors on (docs/runbooks/mode-probe.md), cut from a recorded run.

    python3 -s tools/ros2/probe_clip.py LOGDIR OUT.mkv [--frames 150] [--first auto|K] [--no-est-ok] [--timing-only]

LOGDIR is a run with camera.mkv and flight.aigplog (NOT a held-out test log: 0185, 0200, 0135, 0127, unless --timing-only). OUT.mkv gets FRAMES pictures of
the run's camera (H.264, CRF 16, the camera's own size), and OUT.mkv.pose.csv the flown estimator's pose at each of them:

    k,t_s,n,e,d,roll_rad,pitch_rad,yaw_rad        (k: OUT.mkv's decode index; the est record interpolated at the camera_frame record's
                                                   log time; position and roll / pitch / unwrapped yaw linearly, as gsc_node's EstHistory)

GSC needs the pose: without one every group abstains ("no-attitude") and its cost would be understated, so mode_probe refuses ml_gsc on a
clip without the file. `--first auto` (the default) takes the window with the most mapgate records (the flown detector saw gates) among
the frames the estimator covers; K the camera.mkv frame the clip begins at. camera.mkv's file index i is camera frame first_frame + i:
camera_video.json's first_frame (a look: image_source_node record_video), else meta.json's video.first_frame (the Python process), else 0.

A log with NO est records (a look recorded with fc:=none: no IMU, so the estimator published nothing) is refused, by name, unless
`--no-est-ok`: then the clip is cut from the frames with a camera_frame record and every row of OUT.mkv.pose.csv is NaN -- no attitude,
which is what that graph had. mode_probe then runs V3 as that graph did (no upright prior, no level frame); GSC would abstain on every
frame and its cost be understated (tools/look_eval.py does not time GSC on such a clip, and says why).

`--timing-only` (Neel 2026-12-06: "0185 and 200 footage can go onto the drone, absolutely", for timing): cut a clip from a held-out log
for TIMING the detectors (tools/time_detector.py, the clips in tools/replay/timing_clips.yaml) and nothing else. Timing is not fitting:
the clip measures how long the detectors take, never what they see. The pose file's first lines say TIMING ONLY; no tool may fit, tune,
calibrate or score on such a clip (0185 stays the golden held-out log). The source log is only read, never written.

Offline tooling (Python): the probe itself is C++ (ros2_ws/src/aigp_nodes/src/mode_probe.cpp).
"""
import argparse
import bisect
import json
import math
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "onboard"))
from topic_log import iter_records  # noqa: E402

HELD_OUT = ("0185", "0200", "0135", "0127")
TIMING_ONLY_MARK = "TIMING ONLY"


def held_out_name(run):
    """the held-out log name `run`'s folder starts with (0185_auto -> '0185'), or None"""
    return next((x for x in HELD_OUT if os.path.basename(os.path.normpath(run)).startswith(x)), None)


def _rows(log, topic):
    out = []
    for r in iter_records(log, on_truncated="stop"):
        if r["type"] == "data" and r["topic"] == topic:
            out.append((r["timestamp_ns"] * 1e-9, dict(zip(r["fields"], r["values"]))))
    return out


def _interp(ts, vals, t):
    i = bisect.bisect_left(ts, t)
    if i <= 0:
        return vals[0]
    if i >= len(ts):
        return vals[-1]
    w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
    return [a + w * (b - a) for a, b in zip(vals[i - 1], vals[i])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logdir")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--first", default="auto")
    ap.add_argument("--no-est-ok", action="store_true", help="a log without est records (a look recorded with fc:=none): cut the clip, "
                    "its pose file all NaN (no attitude, as that graph ran)")
    ap.add_argument("--timing-only", action="store_true", help="a held-out log (0185, 0200, ...) is allowed: the clip is for TIMING the "
                    "detectors only (tools/time_detector.py), never for fitting, tuning or scoring; its pose file says so")
    a = ap.parse_args()
    run = os.path.abspath(os.path.expanduser(a.logdir))
    held_out = held_out_name(run)
    if held_out and not a.timing_only:
        raise SystemExit(f"probe_clip: {run} is a held-out test log; cut the clip from another run (--timing-only: a clip for timing only)")
    log, mkv = os.path.join(run, "flight.aigplog"), os.path.join(run, "camera.mkv")
    meta = {}
    try:
        meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
    except (OSError, ValueError):
        pass
    first_frame = int(((meta.get("video") or {}).get("first_frame")) or 0)
    cv = os.path.join(run, "camera_video.json")
    if os.path.isfile(cv):                                     # a look's camera.mkv (image_source_node record_video) says where it begins
        v = json.load(open(cv, encoding="utf-8")).get("first_frame")
        if v is None:
            raise SystemExit(f"probe_clip: {cv} has no first_frame (the camera wrote no frame into the run)")
        first_frame = int(v)
    cams = {int(v["frame"]): t for t, v in _rows(log, "camera_frame")}
    est = [(t, v) for t, v in _rows(log, "est")]
    if not est and not a.no_est_ok:
        raise SystemExit(f"probe_clip: {log} has no est records (no estimator state: recorded without the FC, e.g. a look with fc:=none); "
                         "GSC would have no attitude. --no-est-ok cuts the clip with an all-NaN pose (no attitude, as that graph ran)")
    if not est:
        print(f"probe_clip: {log} has no est records: the pose file is all NaN (no attitude); V3 runs without its upright prior and "
              "level frame, GSC would abstain on every frame")
    ets = [t for t, _ in est]
    # position and roll / pitch / unwrapped yaw (rad), as gsc_node's EstHistory interpolates them
    evals, yaw_prev = [], None
    for _, v in est:
        y = math.radians(v["yaw_deg"])
        if yaw_prev is not None:
            while y - yaw_prev > math.pi:
                y -= 2 * math.pi
            while y - yaw_prev < -math.pi:
                y += 2 * math.pi
        yaw_prev = y
        evals.append([v["px"], v["py"], v["pz"], math.radians(v["roll_deg"]), math.radians(v["pitch_deg"]), y])
    n_file = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                 "stream=nb_read_frames", "-of", "csv=p=0", mkv], capture_output=True, text=True, check=True).stdout.strip())
    # file index i <-> camera frame first_frame + i; covered: its camera_frame record lies inside the est records
    tof = [cams.get(first_frame + i) for i in range(n_file)]
    ok = [t is not None and (not est or ets[0] <= t <= ets[-1]) for t in tof]
    if a.first == "auto":
        gate_t = sorted(t for t, v in _rows(log, "mapgate") if str(v.get("method") or ""))
        best, k0 = -1, None
        for s in range(0, max(1, n_file - a.frames + 1)):
            if not all(ok[s:s + a.frames]):
                continue
            n = bisect.bisect_right(gate_t, tof[s + a.frames - 1]) - bisect.bisect_left(gate_t, tof[s])
            if n > best:
                best, k0 = n, s
        if k0 is None:
            raise SystemExit(f"probe_clip: no window of {a.frames} frames inside the " + ("estimator's records" if est else "camera_frame records"))
        print(f"probe_clip: frames {k0}..{k0 + a.frames - 1} of {n_file} ({best} mapgate records in the window)")
    else:
        k0 = int(a.first)
        if not all(ok[k0:k0 + a.frames]) or k0 + a.frames > n_file:
            raise SystemExit(f"probe_clip: frames {k0}..{k0 + a.frames - 1} are not all covered by the " + ("estimator" if est else "camera_frame records"))
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mkv, "-vf", f"trim=start_frame={k0}:end_frame={k0 + a.frames},setpts=PTS-STARTPTS",
                    "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", out], check=True)
    n_out = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                "stream=nb_read_frames", "-of", "csv=p=0", out], capture_output=True, text=True, check=True).stdout.strip())
    if n_out != a.frames:
        raise SystemExit(f"probe_clip: {out} has {n_out} frames, not {a.frames}")
    with open(out + ".pose.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# probe_clip.py {run} camera.mkv frames {k0}..{k0 + a.frames - 1} (camera frames {first_frame + k0}..)\n")
        if a.timing_only:
            f.write(f"# {TIMING_ONLY_MARK}: cut with --timing-only" + (f" from the held-out log {held_out}" if held_out else "") +
                    "; for timing the detectors, never for fitting, tuning, calibrating or scoring\n")
        if not est:
            f.write("# NO est records in the log (recorded without the FC): no attitude at any frame (NaN)\n")
        f.write("k,t_s,n,e,d,roll_rad,pitch_rad,yaw_rad\n")
        for k in range(a.frames):
            t = tof[k0 + k]
            p = _interp(ets, evals, t) if est else [float("nan")] * 6
            f.write("%d,%.6f,%s\n" % (k, t, ",".join("%.6f" % x for x in p)))
    print(f"probe_clip: {out} ({a.frames} frames) and {out}.pose.csv")


if __name__ == "__main__":
    main()
