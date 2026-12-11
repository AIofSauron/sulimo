#!/usr/bin/env python3
"""tools/traj/vis_gaps.py against the scalar geometry it stands for (onboard/seqlib/geometry.py), and the course table's numbers.

    python3 tools/traj/test_vis_gaps.py        (numpy; imports flight_client and onboard)
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vis_gaps as vg                                                # noqa: E402

fails = []


def chk(ok, what, extra=""):
    print(("PASS " if ok else "FAIL ") + what + ("  " + str(extra) if extra != "" else ""))
    if not ok:
        fails.append(what)


ctx = vg.setup()
geometry, cam, gates, lever = ctx
from seqlib.consts import GATE_OPENING_HALF_M, GATE_RING_HALF_M     # noqa: E402

# 1. R_nb None and the identity are the same view (the blind-start check's level camera, nose north)
c25 = dict(cam, tilt=math.radians(25.0))
same = True
for g in gates:
    for p in ([0.12, 0.02, -1.4], [-10.0, 12.0, -3.0], [5.0, 1.0, -1.0]):
        a = geometry.gate_corners_in_frame(p, g, c25, GATE_OPENING_HALF_M, GATE_RING_HALF_M, margin_deg=4.0)
        b = geometry.gate_corners_in_frame(p, g, c25, GATE_OPENING_HALF_M, GATE_RING_HALF_M, margin_deg=4.0, R_nb=np.eye(3))
        same &= a[0] == b[0]
chk(same, "gate_corners_in_frame: R_nb identity == level, nose north")

# 2. the flatness attitude: at rest, heading 0, the body is level with the nose north; heading 90 deg: nose east
R0 = vg.body_rotation(np.zeros(3), np.zeros(3), 0.0, (0.243, 0.243, 0.0))
R90 = vg.body_rotation(np.zeros(3), np.zeros(3), math.pi / 2, (0.243, 0.243, 0.0))
chk(np.allclose(R0, np.eye(3)) and np.allclose(R90 @ [1, 0, 0], [0, 1, 0]), "body_rotation: level at rest, psi is the NED yaw")
# accelerating north at 1 g: nose down 45 deg (the body's x points down-forward)
Ra = vg.body_rotation(np.zeros(3), np.array([vg.G, 0.0, 0.0]), 0.0, (0.0, 0.0, 0.0))
chk(np.allclose(Ra @ [1, 0, 0], [math.sqrt(0.5), 0, math.sqrt(0.5)]), "body_rotation: 1 g north pitches the nose 45 deg down")
chk(np.allclose(vg.body_rotations(np.zeros(3), np.array([vg.G, 0.0, 0.0]), [0.0, 1.0], (0.0, 0.0, 0.0))[0], Ra),
    "body_rotations == body_rotation")

# 3. the vectorised Findability == the scalar rules, frame by frame, on the course table's busiest stretch
table = os.path.join(vg.ROOT, "courses", "pq1", "traj_loop21_yaw_tilt25.csv")
tab = vg.load_table(table)
tl, cr = vg.timeline(tab, 25.0, 10.0, (0.243, 0.243, 0.0), ("gsc", "v3"), ctx)
F = vg.Findability(25.0, ctx)
ts = np.array([r["t"] for r in tl])
p, R = vg.poses(tab, (0.243, 0.243, 0.0), F.lever, ts)
m = F.masks(p, R)
for r in ("gsc", "v3"):
    sc = np.array([[lab in row[r] for lab in F.labels] for row in tl])
    chk(bool((sc == m[r]).all()), f"Findability {r} == geometry's scalar rule on {len(ts)} frames", int((sc != m[r]).sum()))

# 4. the table's passes: 23 (gate 1 three times, the stack's two), the last at gate 1, every one through the centre
chk(len(cr) == 23 and cr[-1][1] == "1" and min(c[2] for c in cr) > vg.MARGIN_M - 0.01,
    "crossings: 23 passes, the last at gate 1, each within 1 cm of the centre", (len(cr), round(min(c[2] for c in cr), 3)))

print("ALL PASS" if not fails else f"{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
