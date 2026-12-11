#!/usr/bin/env python3
"""Measure which camera frame a run's camera.mkv begins at, from the pictures.

Snapping the file's timestamps to the camera_frame records cannot do it: frames are 33 ms
apart, so a file shifted by whole frames snaps just as well. The pictures can. The flight's own
detector logged every gate it saw (`mapgate`: t_cap, gate, method, range, azimuth, elevation);
a replay of the same run with a trial offset logs the same thing for what IT saw. Where the
trial is wrong by s frames, the replay's frame f shows what the flight saw at frame f + s, so
the gate's elevation over the frames lines up best at that shift -- and the offset is the trial
plus s. On Gollum 0185 (trial 0) the best shift was +30 at 0.021 deg rms; no other shift
within +-80 came under 0.15 (docs/testing/replay.md).

    python3 tools/replay/video_offset.py RUN REPLAY_OUT --trial 0
        RUN         the run directory: csv/mapgate.csv and csv/camera_frame.csv
                    (export_aigplog.py writes them)
        REPLAY_OUT  a `tools/replay/run.py one replay CASE --out DIR` output, made with
                    video.first_frame = --trial
"""
import argparse
import bisect
import csv
import gzip
import math
import os
import sys


def rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("replay_out")
    ap.add_argument("--trial", type=int, required=True, help="the video.first_frame the replay was made with")
    ap.add_argument("--search", type=int, default=80, help="shifts tried either way (frames)")
    ap.add_argument("--method", default="hsv+edges+solvepnp", help="the sighting method compared")
    a = ap.parse_args()

    cam = sorted((float(r["t_mono_s"]), int(r["frame"])) for r in rows(os.path.join(a.run, "csv", "camera_frame.csv")))
    ts = [t for t, _ in cam]
    flight = rows(os.path.join(a.run, "csv", "mapgate.csv"))
    replay = rows(os.path.join(a.replay_out, "mapgate.csv.gz"))

    def nearest(t):
        j = bisect.bisect_left(ts, t)
        c = [i for i in (j - 1, j) if 0 <= i < len(ts)]
        return min(c, key=lambda i: abs(ts[i] - t))

    # the constant between a sighting's t_cap and its frame's stamp (--cam-dt-ms)
    d = sorted(float(r["t_cap"]) - ts[nearest(float(r["t_cap"]))] for r in flight[:500])
    cam_dt = d[len(d) // 2]

    def by_frame(rs):
        """camera frame -> elevation of the ONE gate this method saw (frames with two are dropped)."""
        out, seen = {}, set()
        for r in rs:
            if r["method"] != a.method or not r["gate"]:
                continue
            f = cam[nearest(float(r["t_cap"]) - cam_dt)][1]
            key = (f, r["gate"])
            if key in seen:
                out.pop(key, None)
                continue
            seen.add(key)
            out[key] = float(r["el_deg"])
        return out

    F, R = by_frame(flight), by_frame(replay)
    res = []
    for s in range(-a.search, a.search + 1):
        diffs = [R[(f, g)] - F[(f + s, g)] for (f, g) in R if (f + s, g) in F]
        if len(diffs) < 50:
            continue
        m = sum(diffs) / len(diffs)
        res.append((math.sqrt(sum((x - m) ** 2 for x in diffs) / len(diffs)), s, m, len(diffs)))
    if not res:
        sys.exit("fewer than 50 matched sightings at every shift: nothing to measure")
    res.sort()
    print(f"frames labelled at t_cap {-cam_dt * 1e3:+.1f} ms (a constant for both runs: it cancels in the shift); {len(F)} flight and {len(R)} replay sightings ({a.method})")
    print("  rms deg  shift  mean deg  n")
    for rms, s, m, n in res[:6]:
        print(f"  {rms:7.3f}  {s:+5d}  {m:+8.3f}  {n}")
    best, second = res[0], res[1]
    print(f"video.first_frame = {a.trial + best[1]} (trial {a.trial} {best[1]:+d}): rms {best[0]:.3f} deg over "
          f"{best[3]} sightings; the next best shift {second[1]:+d} at {second[0]:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
