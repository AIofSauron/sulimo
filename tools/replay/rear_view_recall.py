#!/usr/bin/env python3
"""Front and rear views of the course's gates on a REAL run, and the detector's recall on each.

    python3 tools/replay/rear_view_recall.py --run DIR_OF_RUN --sightings S.parquet [--sightings S2.parquet ...]
        [--names V3 V1pV2] [--calib calibration/gollum/camera_intrinsics.json] [--map flight_client/course_map_pq1.json]
        [--tilt-deg 1.27] [--out report.md] [--records-out records.parquet]

A real gate's back is plain red with no white print; its front has the print. The ground truth here is NOT a detector's
output: each map gate is projected through the run's own estimate (`csv/est.csv`: position and attitude, interpolated to
the frame's capture time) and the camera model, so a gate is "in view" whether or not anything found it. The estimate is
good to a few tenths of a metre and a degree or two, so a match is generous (see MATCH_* below) and the numbers are
recall of a gate that is certainly in the picture, not a measurement of accuracy.

SIDE. A gate's through-axis (map `through_axis_ned`) points the way the course passes it. The camera is on the
FRONT side when it is before the gate along that axis (`(camera - centre) . axis < 0`: the drone has yet to fly
through) and on the REAR side when it is past it. A gate near the course's edge of the picture, edge-on (|cos| of the
angle between the view ray and the axis under `EDGE_ON_COS`), is counted separately: its face is not visible from either
side.

IN VIEW. Range `RANGE_MIN_M`..`RANGE_MAX_M`, the projected outer square's centre inside the picture, at least
`MIN_IN_FRAME` of its four corners inside it, not edge-on, and no nearer gate's projected box holds this gate's centre
(a nested gate is another bucket in v3_failure_mining.py).

DETECTED. A published row whose box (the rows' `x1 y1 x2 y2` are at the 960 tap, doubled here) holds the projected centre and whose size is within a factor
`MATCH_SIZE` of the projected outer square's. RANGED: that row has a trusted range within `MATCH_RANGE` of the projected
range. Both per detector, per side, per range band.

Constants are module constants; no state.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RANGE_MIN_M, RANGE_MAX_M = 2.0, 18.0
MIN_IN_FRAME = 3
EDGE_ON_COS = 0.35
MATCH_SIZE = 1.8
MATCH_RANGE = 0.25
OUTER_M = 2.69875
BANDS = ((2, 4), (4, 8), (8, 12), (12, 18))


def rot_zyx(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def load_est(run):
    p = os.path.join(run, "csv", "est.csv")
    e = pd.read_csv(p)
    return e["t_mono_s"].to_numpy(float), e[["px", "py", "pz", "roll_deg", "pitch_deg"]].to_numpy(float), e["yaw_deg"].to_numpy(float)


def pose_at(est, t):
    ts, xyz_rp, yaw = est
    p = np.array([np.interp(t, ts, xyz_rp[:, k]) for k in range(5)])
    yw = np.interp(t, ts, np.unwrap(np.radians(yaw)))
    return p[:3], math.radians(p[3]), math.radians(p[4]), yw


def gate_corners(g):
    c = np.array(g["opening_centre_ned"], float)
    a = np.array(g["through_axis_ned"], float)
    a[2] = 0.0
    a /= np.linalg.norm(a)
    up = np.array([0.0, 0.0, -1.0])
    lat = np.cross(up, a)
    h = OUTER_M / 2.0
    pts = [c + s1 * h * lat + s2 * h * up for s1, s2 in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return c, a, np.array(pts)


def project(pts_ned, p, roll, pitch, yaw, cam_off, tilt_deg, K, dist):
    import cv2
    R = rot_zyx(roll, pitch, yaw)
    ct, st = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    out = []
    for q in pts_ned:
        b = R.T @ (q - p) - cam_off                 # body fwd/right/down from the lens
        xc, yc, zc = ct * b[0] - st * b[2], b[1], st * b[0] + ct * b[2]   # forward, right, down in the tilted frame
        out.append((yc, zc, xc))                    # OpenCV: right, down, forward
    out = np.array(out, float)
    if (out[:, 2] <= 0.1).any():
        return None
    uv, _ = cv2.projectPoints(out.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    return uv.reshape(-1, 2), out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--sightings", nargs="+", required=True)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--calib", default=os.path.join(REPO, "calibration", "gollum", "camera_intrinsics.json"))
    ap.add_argument("--map", default=os.path.join(REPO, "flight_client", "course_map_pq1.json"))
    ap.add_argument("--tilt-deg", type=float, required=True, help="the camera's tilt for the run, up positive (events.txt camera_pitch)")
    ap.add_argument("--out")
    ap.add_argument("--records-out")
    a = ap.parse_args()
    names = a.names or [os.path.basename(s) for s in a.sightings]
    cal = json.load(open(a.calib))
    K = np.array(cal["camera_matrix"], float)
    dist = np.array(cal.get("distortion_coefficients") or [0, 0, 0, 0, 0], float).ravel()
    cam_off = np.array(cal.get("camera_offset_body_m", [0.12, 0.02, 0.013]), float)
    gates = {}
    for g in json.load(open(a.map))["gates"]:
        gates.setdefault(str(g["lap_gate"]), g)       # lap 0's geometry: later laps repeat it
    est = load_est(a.run)
    sig = [pd.read_parquet(s) for s in a.sightings]
    frames = sorted(set(sig[0].camera_frame.astype(int)))
    tcap = sig[0].groupby("camera_frame").t_cap_s.first()
    recs = []
    for fr in frames:
        t = float(tcap[fr])
        if t < est[0][0] or t > est[0][-1]:
            continue
        p, roll, pitch, yaw = pose_at(est, t)
        if p[2] > -0.5:                                # on the ground: not a flying view
            continue
        views = {}
        for k, g in gates.items():
            c, ax, pts = gate_corners(g)
            pr = project(np.vstack([c[None], pts]), p, roll, pitch, yaw, cam_off, a.tilt_deg, K, dist)
            if pr is None:
                continue
            uv, cam = pr
            rng = float(np.linalg.norm(cam[0]))
            inside = [(0 <= u <= 1920 and 0 <= v <= 1080) for u, v in uv[1:]]
            if not (RANGE_MIN_M <= rng <= RANGE_MAX_M) or not (0 <= uv[0][0] <= 1920 and 0 <= uv[0][1] <= 1080) or sum(inside) < MIN_IN_FRAME:
                continue
            ray = (p - c) / max(np.linalg.norm(p - c), 1e-9)
            cosang = float(ray @ ax)
            side = "edge_on" if abs(cosang) < EDGE_ON_COS else ("rear" if cosang > 0 else "front")
            box = (float(uv[1:, 0].min()), float(uv[1:, 1].min()), float(uv[1:, 0].max()), float(uv[1:, 1].max()))
            views[k] = dict(gate=k, range=rng, centre=uv[0], box=box, side=side, size=max(box[2] - box[0], box[3] - box[1]))
        # nested: a nearer gate's box holds this one's centre
        for k, v in list(views.items()):
            if any(o["range"] < v["range"] and o["box"][0] <= v["centre"][0] <= o["box"][2] and o["box"][1] <= v["centre"][1] <= o["box"][3]
                   for kk, o in views.items() if kk != k):
                del views[k]
        for k, v in views.items():
            rec = dict(frame=fr, gate=k, side=v["side"], range_m=v["range"], size_px=v["size"])
            for nm, s in zip(names, sig):
                rows = s[(s.camera_frame == fr) & (s.published.astype(bool))]
                det = rng_ok = False
                for r in rows.itertuples():
                    cx, cy = v["centre"]
                    x1, y1, x2, y2 = (2.0 * r.x1, 2.0 * r.y1, 2.0 * r.x2, 2.0 * r.y2)       # the rows' boxes are at the 960 tap
                    if not (x1 <= cx <= x2 and y1 <= cy <= y2):
                        continue
                    sz = max(x2 - x1, y2 - y1)
                    if not (v["size"] / MATCH_SIZE <= sz <= v["size"] * MATCH_SIZE):
                        continue
                    det = True
                    rg = r.range_m
                    if bool(r.range_trusted) and rg == rg and abs(rg - v["range"]) <= MATCH_RANGE * v["range"]:
                        rng_ok = True
                rec[nm + "_detected"] = det
                rec[nm + "_ranged"] = rng_ok
            recs.append(rec)
    df = pd.DataFrame(recs)
    if a.records_out:
        df.to_parquet(a.records_out)
    lines = ["Run %s, %d frames, %d (frame, gate) views in %.0f-%.0f m. Detected = a published row on the projected gate; ranged = with a trusted range within %.0f %% of the projected one."
             % (a.run, len(frames), len(df), RANGE_MIN_M, RANGE_MAX_M, 100 * MATCH_RANGE), ""]
    hdr = "| side | range m | views | " + " | ".join("%s detected | %s ranged" % (n, n) for n in names) + " |"
    lines += [hdr, "|" + "---|" * (3 + 2 * len(names))]
    for side in ("front", "rear", "edge_on"):
        for lo, hi in BANDS + ((RANGE_MIN_M, RANGE_MAX_M),):
            s = df[(df.side == side) & (df.range_m >= lo) & (df.range_m < hi + (1e-9 if hi == RANGE_MAX_M else 0))]
            if not len(s):
                continue
            cells = ["%d (%.0f %%)" % (s[n + "_detected"].sum(), 100 * s[n + "_detected"].mean()) + " | " + "%d (%.0f %%)" % (s[n + "_ranged"].sum(), 100 * s[n + "_ranged"].mean()) for n in names]
            lines.append("| %s | %s | %d | %s |" % (side, "%d-%d" % (lo, hi) if (lo, hi) != (RANGE_MIN_M, RANGE_MAX_M) else "all", len(s), " | ".join(cells)))
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
