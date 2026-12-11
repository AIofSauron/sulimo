#!/usr/bin/env python3
"""The predicted GAPS in what the camera can find along an se3 table: offline, from the geometry alone.

    python3 tools/traj/vis_gaps.py TABLE.csv --tilt-deg 25 [--rule gsc|v3|both] [--fps 30] [--drag 0.243 0.243 0]
                                   [--json OUT] [--timeline OUT.csv] [--quiet]

At every camera frame (--fps) of the course, from the table's start (COURSE entry: the table starts at the hover point) to its
LAST GATE PASS (the window Neel scores, 2026-11-20), the body's attitude is the one se3 flies there (the flatness of the
table's acceleration, its drag and its heading psi: yaw_se3.py's, flatness.cpp's), the lens is the calibration's lever arm off
it, and the camera is tilted up --tilt-deg on the body. A map opening is FINDABLE on a frame when its centre is within
LOC_MAX_RANGE_M (18 m: the far bound past which nothing is ranged) and, by --rule (onboard/seqlib/geometry.py, the same tests
the blind-start check uses):

  gsc  gsc_findable: both outer corners of one side of its ring GSC_EDGE_MARGIN_DEG (4 deg) inside the picture
       (ml_gsc, the default detector mode: GSC finds a gate from one bar);
  v3   v2_fittable: four or more of its eight corners 3 px inside the 960-wide tap's picture, not collinear (V3's corner path,
       DET_V2_FILTER_MIN_CONFIRMED / DET_V2_RING_SPAN as params.yaml has them).

A GAP is the time between consecutive frames on which SOME gate is findable (the window's ends count as edges). Printed per
rule: the worst gap and where (between which passes), the number over 0.25 s, and the share of the course with a gate in view;
then the table's lap time (the last pass), its peak speed, tilt and yaw rate, and each pass's margin (gates.py's: 0.479 m,
the opening's half less the prop circle, less the larger offset from the centre).

What it does NOT model: the detector failing on a findable view (blur, a gate too small or edge-on, the estimator rejecting the
row), the drone's tracking error (the nose lags the reference by up to ~10 deg), occlusion by other gates. It predicts the
geometry's part of the gaps; validated against Gazebo SITL (docs/configuration/tuning.md, "The heading table's gaps").
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "onboard"), os.path.join(ROOT, "flight_client"), os.path.join(ROOT, "onboard", "msp")]

G = 9.80665
MARGIN_M = 0.479            # sim/tools/gates.py: inside when both offsets < 0.749 - 0.27 (the prop circle)
GAP_S = 0.25                # Neel's bar: the worst gap between valid updates of any gate
V3_MARGIN_PX = 3.0          # geometry.V2_CORNER_BORDER_MARGIN_PX at the detector's 960 tap


DRONE = "gollum"            # whose lens (--drone; yaw_se3.py --drone sets it)
MAP_PATH = None             # the course map (--map; yaw_se3.py --map sets it): None = map_fusion's default, PQ1's survey


def setup():
    """The camera (DRONE's calibration at the 960 tap) and the course map's openings (MAP_PATH, else PQ1's survey)."""
    import params
    params.override({"AIGP_DRONE": DRONE, "DET_CALIB": 1, "DET_CALIB_FRAME_W": 960.0}, f"vis_gaps: {DRONE}'s lens at the tap")
    import camera_model
    import map_fusion
    from seqlib import geometry
    gates = map_fusion.load_map(MAP_PATH) if MAP_PATH else map_fusion.load_map()
    return geometry, geometry.camera_field(), gates, np.asarray(camera_model.CAM_OFFSET_BODY, float)


def load_table(path):
    rows = list(csv.DictReader(open(path)))
    cols = list(rows[0].keys())
    T = np.array([[float(r[k]) for k in cols] for r in rows])
    c = {k: i for i, k in enumerate(cols)}
    out = dict(t=T[:, c["t"]], P=T[:, [c["pn"], c["pe"], c["pd"]]], V=T[:, [c["vn"], c["ve"], c["vd"]]],
               A=T[:, [c["an"], c["ae"], c["ad"]]], psi=T[:, c["psi"]], psi_d=T[:, c["psi_d"]], psi_dd=T[:, c["psi_dd"]])
    if "qw" in c:
        out["Q"] = T[:, [c["qw"], c["qx"], c["qy"], c["qz"]]]
    return out


def rot_from_quat(q):
    qw, qx, qy, qz = [float(x) for x in q]
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], float)


def body_rotation(v, acc, psi, drag, drag_kq=0.0):
    """R (body FRD -> NED) se3 flies at velocity v, acceleration acc (NED) and heading psi: yaw_se3.py's views(), flatness.cpp's."""
    C = np.array([1.0, -1.0, -1.0])
    vz, az = C * v, C * acc
    fq = (float(drag_kq) * float(np.linalg.norm(vz)) * vz) if drag_kq else 0.0
    alpha = az + G * np.array([0.0, 0.0, 1.0]) + drag[0] * vz + fq
    beta = az + G * np.array([0.0, 0.0, 1.0]) + drag[1] * vz + fq
    pz = -psi
    yC = np.array([-math.sin(pz), math.cos(pz), 0.0])
    xB = np.cross(yC, alpha)
    nx = float(np.linalg.norm(xB))
    xB = (xB / nx) if nx > 1e-9 else np.array([math.cos(pz), math.sin(pz), 0.0])
    yB = np.cross(beta, xB)
    ny = float(np.linalg.norm(yB))
    yB = (yB / ny) if ny > 1e-9 else yC
    zB = np.cross(xB, yB)
    M = np.diag([1.0, -1.0, -1.0]) @ np.stack([xB, yB, zB]) @ np.diag(C)     # NED offset -> body FRD
    return M.T


def body_rotations(v, acc, psis, drag, drag_kq=0.0):
    """body_rotation at one state for many headings: (H,3,3)."""
    C = np.array([1.0, -1.0, -1.0])
    vz, az = C * v, C * acc
    fq = (float(drag_kq) * float(np.linalg.norm(vz)) * vz) if drag_kq else 0.0
    alpha = az + G * np.array([0.0, 0.0, 1.0]) + drag[0] * vz + fq
    beta = az + G * np.array([0.0, 0.0, 1.0]) + drag[1] * vz + fq
    pz = -np.asarray(psis, float)
    yC = np.stack([-np.sin(pz), np.cos(pz), np.zeros_like(pz)], 1)
    xB = np.cross(yC, alpha)
    nx = np.linalg.norm(xB, axis=1, keepdims=True)
    xB = np.where(nx > 1e-9, xB / np.maximum(nx, 1e-9), np.stack([np.cos(pz), np.sin(pz), np.zeros_like(pz)], 1))
    yB = np.cross(beta, xB)
    ny = np.linalg.norm(yB, axis=1, keepdims=True)
    yB = np.where(ny > 1e-9, yB / np.maximum(ny, 1e-9), yC)
    zB = np.cross(xB, yB)
    M = np.diag([1.0, -1.0, -1.0])[None] @ np.stack([xB, yB, zB], 1) @ np.diag(C)[None]
    return np.transpose(M, (0, 2, 1))


def crossings(tab, gates):
    """(t, label, margin_m, lateral, vertical) of every pass of the table through an opening, in time order."""
    P, t = tab["P"], tab["t"]
    out = []
    for g in gates:
        c, ax = g["p"], g["axis"]
        lat = np.array([-ax[1], ax[0], 0.0]) / math.hypot(ax[0], ax[1])
        s = (P - c) @ ax
        for k in np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]:
            u = s[k] / (s[k] - s[k + 1])
            p = P[k] + u * (P[k + 1] - P[k])
            y, z = float((p - c) @ lat), float(-(p - c)[2])
            if max(abs(y), abs(z)) < 1.0:
                out.append((float(t[k] + u * (t[k + 1] - t[k])), g["label"], MARGIN_M - max(abs(y), abs(z)), y, z))
    return sorted(out)


class Findability:
    """geometry.gate_corners_in_frame + gsc_findable / v2_fittable for many poses at once (numpy): the same pinhole and edge
    tests, the rules as look-up tables over the 256 corner patterns (so v2_fittable's collinearity test is its own).
    masks(p_lens (N,3), R_nb (N,3,3)) -> {rule: (N, gates) bool}, the far bound applied. test_vis_gaps.py holds it to the
    scalar functions."""

    def __init__(self, tilt_deg, ctx=None):
        import params
        from seqlib.consts import GATE_OPENING_HALF_M, GATE_RING_HALF_M
        geometry, cam, gates, lever = ctx or setup()
        self.gates, self.lever = gates, lever
        self.labels = [g["label"] for g in gates]
        self.far = float(params.get("LOC_MAX_RANGE_M"))
        min_conf = int(params.get("DET_V2_FILTER_MIN_CONFIRMED")) if bool(params.get("DET_V2_LOCALIZE_FILTER")) else 4
        ring_span = bool(params.get("DET_V2_RING_SPAN"))
        pats = [[bool(k >> i & 1) for i in range(8)] for k in range(256)]
        self.lut = {"gsc": np.array([geometry.gsc_findable(p) for p in pats]),
                    "v3": np.array([geometry.v2_fittable(p, min_conf, ring_span) for p in pats])}
        t = math.radians(tilt_deg)
        self.o = np.array([math.cos(t), 0.0, -math.sin(t)])
        self.dn = np.array([math.sin(t), 0.0, math.cos(t)])
        corners = []
        for g in gates:
            ax = np.asarray(g["axis"], float)
            right = np.array([-ax[1], ax[0], 0.0])
            right /= max(float(np.linalg.norm(right)), 1e-9)
            up = np.array([0.0, 0.0, -1.0])
            corners.append([g["p"] + h * (sr * right + su * up) for h in (GATE_OPENING_HALF_M, GATE_RING_HALF_M)
                            for sr, su in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
        self.C = np.array(corners)                                   # gates x 8 x 3
        self.centres = np.array([g["p"] for g in gates])
        u_lo, u_hi = math.tan(cam["az_min"]), math.tan(cam["az_max"])
        v_lo, v_hi = -math.tan(cam["el_max"]), -math.tan(cam["el_min"])
        self.box = {}
        md = math.radians(geometry.GSC_EDGE_MARGIN_DEG)
        self.box["gsc"] = (max(u_lo, math.tan(cam["az_min"] + md)), min(u_hi, math.tan(cam["az_max"] - md)),
                           max(v_lo, -math.tan(cam["el_max"] - md)), min(v_hi, -math.tan(cam["el_min"] + md)))
        mg = V3_MARGIN_PX / float(cam["fx"])
        self.box["v3"] = (u_lo + mg, u_hi - mg, v_lo + mg, v_hi - mg)

    def masks(self, p_lens, R_nb, rules=("gsc", "v3")):
        d = self.C[None] - p_lens[:, None, None, :]                  # N x gates x 8 x 3 (NED)
        b = np.einsum("nji,ngkj->ngki", R_nb, d)                     # body FRD: R^T d
        depth = b @ self.o
        with np.errstate(divide="ignore", invalid="ignore"):
            u, v = b[..., 1] / depth, (b @ self.dn) / depth
        near = np.linalg.norm(self.centres[None] - p_lens[:, None, :], axis=2) <= self.far
        w = 1 << np.arange(8)
        out = {}
        for r in rules:
            lo_u, hi_u, lo_v, hi_v = self.box[r]
            ok = (depth > 0.1) & (u >= lo_u) & (u <= hi_u) & (v >= lo_v) & (v <= hi_v)
            out[r] = self.lut[r][(ok * w).sum(-1)] & near
        return out


def poses(tab, drag=(0.243, 0.243, 0.0), lever=np.zeros(3), ts=None, psi=None):
    """(p_lens (N,3), R_nb (N,3,3)) at times ts (the table's rows nearest), at the table's heading or `psi` (N,)."""
    t = tab["t"]
    ks = np.minimum(np.round(np.asarray(ts) / (t[1] - t[0])).astype(int), len(t) - 1)
    hs = tab["psi"][ks] if psi is None else psi
    if "Q" in tab and psi is None:
        R = np.array([rot_from_quat(tab["Q"][k]) for k in ks])
    else:
        R = np.array([body_rotation(tab["V"][k], tab["A"][k], h, drag) for k, h in zip(ks, hs)])
    return tab["P"][ks] + R @ lever, R


def timeline(tab, tilt_deg, fps=30.0, drag=(0.243, 0.243, 0.0), rules=("gsc", "v3"), ctx=None, psi_offset_deg=0.0, drag_kq=0.0):
    """Per camera frame: t, and for each rule the labels of the findable openings (at the table's heading + psi_offset_deg)."""
    import params
    geometry, cam, gates, lever = ctx or setup()
    from seqlib.consts import GATE_OPENING_HALF_M, GATE_RING_HALF_M
    cam = dict(cam, tilt=math.radians(tilt_deg))
    far = float(params.get("LOC_MAX_RANGE_M"))
    min_conf = int(params.get("DET_V2_FILTER_MIN_CONFIRMED")) if bool(params.get("DET_V2_LOCALIZE_FILTER")) else 4
    ring_span = bool(params.get("DET_V2_RING_SPAN"))
    t = tab["t"]
    cr = crossings(tab, gates)
    t_end = cr[-1][0] if cr else float(t[-1])
    ts = np.arange(0.0, t_end + 1e-9, 1.0 / fps)
    out = []
    for tt in ts:
        k = min(int(round(tt / (t[1] - t[0]))), len(t) - 1)
        if "Q" in tab and psi_offset_deg == 0.0:
            R = rot_from_quat(tab["Q"][k])
        else:
            R = body_rotation(tab["V"][k], tab["A"][k], tab["psi"][k] + math.radians(psi_offset_deg), drag, drag_kq)
        p = tab["P"][k] + R @ lever
        row = {"t": float(tt)}
        for rule in rules:
            seen = []
            for g in gates:
                if float(np.linalg.norm(g["p"] - p)) > far:
                    continue
                if rule == "gsc":
                    in8, _ = geometry.gate_corners_in_frame(p, g, cam, GATE_OPENING_HALF_M, GATE_RING_HALF_M,
                                                            margin_deg=geometry.GSC_EDGE_MARGIN_DEG, R_nb=R)
                    ok = geometry.gsc_findable(in8)
                else:
                    in8, _ = geometry.gate_corners_in_frame(p, g, cam, GATE_OPENING_HALF_M, GATE_RING_HALF_M,
                                                            margin_px=V3_MARGIN_PX, R_nb=R)
                    ok = geometry.v2_fittable(in8, min_conf, ring_span)
                if ok:
                    seen.append(g["label"])
            row[rule] = seen
        out.append(row)
    return out, cr


def gaps(tl, rule, cr, gap_s=GAP_S):
    """(worst, its start, where, [(start, length, where) over gap_s], share of frames with a gate) for one rule."""
    ts = np.array([r["t"] for r in tl])
    vis = np.array([bool(r[rule]) for r in tl])
    edges = np.concatenate([[ts[0]], ts[vis], [ts[-1]]])
    d = np.diff(edges)

    def where(a, b):
        pr = [c[1] for c in cr if c[0] <= a]
        nx = [c[1] for c in cr if c[0] >= b]
        return f"{pr[-1] if pr else 'start'}>{nx[0] if nx else 'end'}"
    k = int(np.argmax(d))
    big = [(float(edges[i]), float(d[i]), where(edges[i], edges[i + 1])) for i in np.nonzero(d > gap_s)[0]]
    return dict(worst_s=float(d[k]), worst_at_s=float(edges[k]), worst_where=where(edges[k], edges[k + 1]),
                n_over=len(big), over=big, share=float(vis.mean()))


def table_stats(tab, drag=(0.243, 0.243, 0.0), drag_kq=0.0):
    v = np.linalg.norm(tab["V"], axis=1)
    tilt = []
    for k in range(0, len(tab["t"]), 5):
        R = rot_from_quat(tab["Q"][k]) if "Q" in tab else body_rotation(tab["V"][k], tab["A"][k], tab["psi"][k], drag, drag_kq)
        tilt.append(math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2])))))
    return dict(duration_s=float(tab["t"][-1]), peak_speed=float(v.max()), peak_tilt_deg=float(max(tilt)),
                peak_yaw_dps=float(np.degrees(np.abs(tab["psi_d"]).max())),
                peak_yaw_dps2=float(np.degrees(np.abs(tab["psi_dd"]).max())))


def evaluate(path, tilt_deg, fps=30.0, drag=(0.243, 0.243, 0.0), rules=("gsc", "v3"), ctx=None, psi_offsets=(), drag_kq=0.0):
    tab = load_table(path)
    tl, cr = timeline(tab, tilt_deg, fps, drag, rules, ctx, drag_kq=drag_kq)
    res = dict(table=path, tilt_deg=tilt_deg, last_pass_s=cr[-1][0] if cr else None, stats=table_stats(tab, drag, drag_kq),
               passes=[dict(t=c[0], gate=c[1], margin_m=c[2], lateral=c[3], vertical=c[4]) for c in cr],
               least_margin_m=min(c[2] for c in cr) if cr else None)
    for r in rules:
        res[r] = gaps(tl, r, cr)
    for off in psi_offsets:                                  # the nose off the reference (it lags by up to ~10 deg)
        tlo, _ = timeline(tab, tilt_deg, fps, drag, rules, ctx, off, drag_kq=drag_kq)
        res["psi%+g" % off] = {r: gaps(tlo, r, cr) for r in rules}
    return res, tl


def main():
    global MAP_PATH, DRONE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("table")
    ap.add_argument("--tilt-deg", type=float, required=True)
    ap.add_argument("--rule", choices=("gsc", "v3", "both"), default="both")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--drag", type=float, nargs=3, default=[0.243, 0.243, 0.0])
    ap.add_argument("--drag-kq", type=float, default=0.0)
    ap.add_argument("--json")
    ap.add_argument("--map", default=None, help="the course map whose openings are judged (default PQ1's survey, course_map_pq1.json; "
                    "a course's own: make_tilt_tables.py --course passes it)")
    ap.add_argument("--drone", default=DRONE, help="whose camera calibration the view is judged through (default %(default)s)")
    ap.add_argument("--timeline", help="write each frame's findable openings per rule here (csv)")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--psi-offset-deg", type=float, nargs="*", default=[],
                    help="also score the heading off the table's by these (deg): the nose's lag")
    a = ap.parse_args()
    DRONE = a.drone
    MAP_PATH = os.path.abspath(a.map) if a.map else None
    rules = ("gsc", "v3") if a.rule == "both" else (a.rule,)
    res, tl = evaluate(a.table, a.tilt_deg, a.fps, a.drag, rules, psi_offsets=a.psi_offset_deg, drag_kq=a.drag_kq)
    s = res["stats"]
    print(f"{os.path.basename(a.table)} at {a.tilt_deg:g} deg: last gate pass {res['last_pass_s']:.2f} s (table {s['duration_s']:.2f} s), "
          f"peak {s['peak_speed']:.1f} m/s, tilt {s['peak_tilt_deg']:.0f} deg, yaw {s['peak_yaw_dps']:.0f} deg/s "
          f"{s['peak_yaw_dps2']:.0f} deg/s2; least pass margin {res['least_margin_m']:+.2f} m "
          f"({min(res['passes'], key=lambda p: p['margin_m'])['gate']})")
    for r in rules:
        g = res[r]
        print(f"  {r:3s}  worst gap {g['worst_s']:.2f} s at {g['worst_at_s']:.2f} s ({g['worst_where']}), {g['n_over']} over {GAP_S:g} s, "
              f"a gate findable on {100 * g['share']:.0f} % of frames" + ("" if a.quiet else ":  " +
              " ".join(f"{d:.2f}@{w}({t0:.1f})" for t0, d, w in g["over"])))
    for off in a.psi_offset_deg:
        print(f"  heading {off:+g} deg: " + "  ".join(f"{r} worst {res['psi%+g' % off][r]['worst_s']:.2f} s, "
                                                    f"{res['psi%+g' % off][r]['n_over']} over" for r in rules))
    if not a.quiet:
        print("  passes: " + " ".join(f"{p['gate']}@{p['t']:.1f}{p['margin_m']:+.2f}" for p in res["passes"]))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    if a.timeline:
        with open(a.timeline, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["t"] + list(rules))
            for row in tl:
                w.writerow([f"{row['t']:.4f}"] + ["+".join(row[r]) for r in rules])


if __name__ == "__main__":
    main()
