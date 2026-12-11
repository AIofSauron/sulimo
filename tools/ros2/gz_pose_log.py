#!/usr/bin/env python3
"""The pose Gazebo renders the drone camera from, as a CSV for gt_corners.py: every simulation
step's /model/drone/pose (gazebo_world.py puts a PosePublisher on the drone), stamped with
Gazebo's sim time, the clock a recorded frame's `sim` stamp is on.

    python3 -s tools/ros2/gz_pose_log.py --out RUN/gz_pose.csv          # until Ctrl-C
    python3 -s tools/ros2/gt_corners.py --truth RUN/gz_pose.csv --interp hold --frames RUN/frames --clock sim ...

Why not /sim/truth: in the closed loop Gazebo's drone is moved by gz_pose.py from /sim/truth at
50 Hz, through a service call, so what a picture shows is the last pose that arrived before it was
rendered, not the plant's pose at the picture's stamp. The pose here is piecewise constant (it
changes when a set_pose lands), hence `--interp hold`. In playback (tools/quad) the same holds.

Columns: t (sim s), pn pe pd (NED, m), vn ve vd (0: not measured), qw qx qy qz (FRD to NED):
Gazebo's x north, y west, z up turned back (gz_pose.py's frames).
"""
import argparse
import csv
import signal
import sys
import threading
import time


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topic", default="/model/drone/pose")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this much wall time (0: at Ctrl-C)")
    a = ap.parse_args(argv)
    from gz.msgs10.pose_pb2 import Pose
    from gz.transport13 import Node
    lock = threading.Lock()
    rows = []

    def on_pose(m):
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nsec
        p, q = m.position, m.orientation
        with lock:
            rows.append((t, p.x, -p.y, -p.z, q.w, q.x, -q.y, -q.z))

    node = Node()
    if not node.subscribe(Pose, a.topic, on_pose):
        raise SystemExit(f"gz_pose_log: cannot subscribe to {a.topic}")
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    t0 = time.time()
    while not stop.is_set() and (a.seconds <= 0 or time.time() - t0 < a.seconds):
        time.sleep(0.1)
    with lock:
        data = sorted(set(rows))
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "pn", "pe", "pd", "vn", "ve", "vd", "qw", "qx", "qy", "qz"])
        for t, n, e, d, qw, qx, qy, qz in data:
            w.writerow([f"{t:.6f}", f"{n:.6f}", f"{e:.6f}", f"{d:.6f}", 0, 0, 0, f"{qw:.9f}", f"{qx:.9f}", f"{qy:.9f}", f"{qz:.9f}"])
    print(f"gz_pose_log: {len(data)} poses -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
