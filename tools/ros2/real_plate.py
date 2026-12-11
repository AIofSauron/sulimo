#!/usr/bin/env python3
"""Real-plate mode (VALIDATION ONLY, never training): the sim's gates composited onto the REAL frame
at the same pose, so the backdrop is the hall itself and only the gates are the sim's.

    python3 -s tools/ros2/real_plate.py package --run RUN --renders DIR --scenario NAME --number N
    python3 -s tools/ros2/real_plate.py frames  --run RUN --renders DIR --frames LIST --out DIR

For each camera frame k of the run:
  1. THE SIM GATES. render_poses.py's picture of frame k (the 2 ms sub-pose render), through the
     sensor model (sensor_sim.Sensor: PSF, noise, chroma blur, chroma noise; a seed per frame), and
     the gates' exact silhouette: venue_assets.gate_mesh (the panel, its depth, the stand) put at
     the map's openings as gazebo_world puts it, every triangle clipped at the camera's near plane
     and filled in the undistorted pinhole Gazebo renders, then taken through the same distort map
     (sim_camera) as the picture; alpha = that mask blurred by the PSF's sigma.
  2. THE PLATE. 0185's own frame k (camera.mkv, decoded in order) with its real gates removed
     (Composer.removal): about each sim gate, the band its estimate's error allows (0.35 m at its
     range, 6..120 px) minus its opening shrunk by the same, and in that band only the gate-like
     pixels (r - max(g, b) > 35, or near-white: the print and the lit edges), grown 3 px; plus
     the real labels' rings (labels_0185_auto.parquet, any verdict) grown 6 px. The opening's real
     background stays. Inpainted with cv2 Telea (radius 3) at the 960 tap, the fill upsampled into
     the mask.
  3. comp = plate (1 - alpha) + sim alpha.

`package` streams the composites of the whole run into sim_run.mirror (camera.mkv through the
board's H.264, the run's log and CSVs, the sim labels): nothing is written per frame. The plate is
then encoded twice (the board's H.264 and ours): the backdrop carries a second generation of
codec loss the sim's gates do not.

NOT KNOWN: how well the removal works where the estimate is far off (0185's first frames on the pad:
the labels sit ~100 px off the real gates); a real occluder in front of a gate is painted over by
the sim gate.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
REAL_LABELS = os.path.join(REPO, "tools", "learned", "data", "labels_0185_auto.parquet")
ERR_M = 0.35            # the estimate's error allowance about a sim gate (0.2-0.5 m in hover, CLAUDE.md)
RED_DOM = 35
INNER_OVER_OUTER = 1.4986 / 2.69875
Z_NEAR = 0.05


def gate_triangles(gates):
    """[(world NED triangles (T, 3, 3))] per gate: venue_assets.gate_mesh (gate_top above 3 m) placed as
    gazebo_world._venue_gate places it (model x = the through-axis, y left, z up; yaw -atan2(e, n))."""
    import venue_assets as va
    meshes = {True: va.gate_mesh(True), False: va.gate_mesh(False)}
    out = []
    for g in gates:
        n, e, d = (float(x) for x in g["p"])
        m = meshes[-d <= 3.0]
        tris = []
        for pos, _nor, _tex, idx in m.prims.values():
            P = np.asarray(pos, float)
            I = np.asarray(idx, int).reshape(-1, 3)
            tris.append(P[I])
        T = np.concatenate(tris)                             # (T, 3, 3) model frame
        yaw = -math.atan2(float(g["axis"][1]), float(g["axis"][0]))
        c, s = math.cos(yaw), math.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        gz = T @ Rz.T + np.array([n, -e, -d])               # Gazebo's world: x north, y west, z up
        out.append(gz * np.array([1.0, -1.0, -1.0]))        # back to NED
    return out


def _clip_near(poly, z0=Z_NEAR):
    """A convex polygon (N, 3) in camera coordinates clipped to z >= z0 (Sutherland-Hodgman)."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[2] >= z0, b[2] >= z0
        if ina:
            out.append(a)
        if ina != inb:
            t = (z0 - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


def silhouette_render(cam, p, R, tris_by_gate, render):
    """The gates' mask (uint8 0/255) in the undistorted pinhole render (render_pinhole's W, H, f, cx, cy)."""
    import cv2
    W, H, f, cx, cy, _ = render
    m = np.zeros((H, W), np.uint8)
    c0 = cam.centre(p, R)
    Rc = cam.R_world_cv(R)
    for T in tris_by_gate:
        Xc = (T.reshape(-1, 3) - c0) @ Rc
        Xc = Xc.reshape(-1, 3, 3)
        if (Xc[:, :, 2] < Z_NEAR).all():
            continue
        for tri in Xc:
            if (tri[:, 2] < Z_NEAR).all():
                continue
            poly = tri if (tri[:, 2] >= Z_NEAR).all() else _clip_near(tri)
            if len(poly) < 3:
                continue
            uv = np.stack([f * poly[:, 0] / poly[:, 2] + cx, f * poly[:, 1] / poly[:, 2] + cy], 1)
            uv = np.clip(uv, -4 * W, 5 * W)
            cv2.fillConvexPoly(m, np.round(uv * 16).astype(np.int32), 255, lineType=cv2.LINE_8, shift=4)
    return m


def real_label_rings(path):
    """{file frame: [(outer (N, 2), inner (M, 2) or None)]} from the real labels, any verdict, >= 3
    finite outer corners (the inner square only when it too has >= 3)."""
    import pandas as pd
    L = pd.read_parquet(path, columns=["frame_id", "gate_id", "kpt_idx", "x", "y", "v"])
    L = L[(L.v >= 1) & np.isfinite(L.x) & np.isfinite(L.y)]
    out = {}
    for (k, _g), grp in L.groupby(["frame_id", "gate_id"]):
        grp = grp.sort_values("kpt_idx")
        o = grp[grp.kpt_idx >= 4][["x", "y"]].to_numpy(float)
        i = grp[grp.kpt_idx < 4][["x", "y"]].to_numpy(float)
        if len(i) < 3 and len(o) == 4:
            # the opening from the outer square: the gate's own ratio, through the homography
            import cv2
            sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
            H = cv2.getPerspectiveTransform(sq, o.astype(np.float32))
            i = cv2.perspectiveTransform((sq * INNER_OVER_OUTER)[None], H)[0].astype(float)
        elif len(i) < 3:
            continue                    # three outer corners and no opening: the band covers it
        if len(o) >= 3:
            out.setdefault(int(k), []).append((o, i if len(i) >= 3 else None))
    return out


class Composer:
    def __init__(self, run, renders, fit=None, real_labels=REAL_LABELS, seed=0):
        import gt_corners
        import render_poses
        import sim_camera as sc
        import venue_measure
        import tempfile
        self.renders, self.seed = renders, seed
        self.poses = venue_measure.RunPoses(run)
        bundle = json.load(open(render_poses.make_bundle(os.path.join(tempfile.mkdtemp(prefix="real_plate_"), "bundle.json"),
                                                         "gollum"), encoding="utf-8"))
        cam_file = sc.Camera.from_bundle(bundle)
        self.cam = sc.Camera(cam_file.width, cam_file.height, cam_file.K, cam_file.dist, math.radians(self.poses.tilt_deg),
                             cam_file.lever)
        self.render = cam_file.render_pinhole()
        self.mx, self.my = cam_file.distort_map(self.render)
        self.tris = gate_triangles(gt_corners.load_gates())
        self.f_px = float(self.cam.K[0, 0])
        self.gate_p = [g["p"] for g in gt_corners.load_gates()]
        self.fit = fit
        self.rings = real_label_rings(real_labels) if real_labels else {}

    def sim_picture(self, cf):
        import cv2
        import sensor_sim
        img = cv2.imread(os.path.join(self.renders, f"{cf:06d}.png"), cv2.IMREAD_COLOR)
        sen = sensor_sim.Sensor.load(self.fit or sensor_sim.FIT_FILE, seed=self.seed * 1000003 + cf)
        return sen.apply(img)

    def gate_masks(self, cf):
        """[(silhouette uint8 0/1, range m)] per visible gate, in the distorted 1920 picture."""
        import cv2
        _t, p, R, _armed = self.poses.at(cf, clamp=True)
        c0 = self.cam.centre(p, R)
        out = []
        for T, gp in zip(self.tris, self.gate_p):
            sil_r = silhouette_render(self.cam, p, R, [T], self.render)
            if not sil_r.any():
                continue
            sil = cv2.remap(sil_r, self.mx, self.my, cv2.INTER_LINEAR)
            if not (sil > 127).any():
                continue
            out.append(((sil > 127).astype(np.uint8), max(float(np.linalg.norm(np.asarray(gp) - c0)), 0.5)))
        return out

    def removal(self, cf, real_bgr, gms):
        """Where the real gates are: per sim gate, the band about its silhouette that the estimate's
        error allows (ERR_M at its range, 6..120 px) minus its opening shrunk by the same, and in it
        only the gate-like pixels (red-dominant, or the print's and edges' near-white), grown 3 px;
        plus the real labels' rings (outer minus inner) grown 6 px. The opening's real background
        is kept."""
        import cv2
        x = real_bgr.astype(np.int16)
        hsv = cv2.cvtColor(real_bgr, cv2.COLOR_BGR2HSV)
        gatelike = ((x[..., 2] - np.maximum(x[..., 0], x[..., 1])) > RED_DOM) | ((hsv[..., 2] > 190) & (hsv[..., 1] < 70))
        band = np.zeros(gatelike.shape, bool)
        for sil, rng in gms:
            d = int(min(120, max(6, round(ERR_M * self.f_px / rng))))
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
            hull = np.zeros_like(sil)
            pts = cv2.findNonZero(sil)
            cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
            hole = cv2.erode(hull & (1 - sil), k)
            band |= cv2.dilate(sil, k).astype(bool) & ~hole.astype(bool)
        rem = cv2.dilate((band & gatelike).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        lab = np.zeros(rem.shape, np.uint8)
        for o, i in self.rings.get(cf - self.poses.first, []):
            ring = np.zeros_like(lab)
            cv2.fillConvexPoly(ring, cv2.convexHull(np.round(o).astype(np.int32)), 1)
            if i is not None:
                cv2.fillConvexPoly(ring, cv2.convexHull(np.round(i).astype(np.int32)), 0)
            lab |= ring
        if lab.any():
            rem |= cv2.dilate(lab, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))).astype(bool)
        return rem

    def compose(self, cf, real_bgr):
        import cv2
        gms = self.gate_masks(cf)
        sil = np.zeros(real_bgr.shape[:2], np.uint8)
        for m, _r in gms:
            sil |= m
        alpha = cv2.GaussianBlur(sil.astype(np.float32), (0, 0), 1.8)
        rem = self.removal(cf, real_bgr, gms)
        plate = real_bgr
        if rem.any():
            small = cv2.resize(real_bgr, (960, 540), interpolation=cv2.INTER_AREA)
            ms = cv2.resize(rem.astype(np.uint8), (960, 540), interpolation=cv2.INTER_NEAREST)
            ms = cv2.dilate(ms, np.ones((3, 3), np.uint8))
            fill = cv2.inpaint(small, ms * 255, 3, cv2.INPAINT_TELEA)
            fill = cv2.resize(fill, (1920, 1080), interpolation=cv2.INTER_LINEAR)
            plate = real_bgr.copy()
            plate[rem] = fill[rem]
        sim = self.sim_picture(cf)
        a = alpha[..., None]
        out = plate.astype(np.float32) * (1.0 - a) + sim.astype(np.float32) * a
        return np.clip(np.rint(out), 0, 255).astype(np.uint8), {"removed_frac": float(rem.mean())}


_C = None


def _init(run, renders, fit, real_labels, seed):
    global _C
    _C = Composer(run, renders, fit, real_labels, seed)


def _job(arg):
    cf, real = arg
    return cf, _C.compose(cf, real)[0]


def composites(a, cfs):
    """(camera frame, composite) in order, a pool of workers, the real frames decoded in order here."""
    import multiprocessing as mp
    import venue_measure
    poses = venue_measure.RunPoses(a.run)
    want = {cf - poses.first for cf in cfs}
    src = ((k + poses.first, img) for k, img in venue_measure.video_frames(os.path.join(a.run, "camera.mkv"), want))
    # built here, before the pool, so a failure stops the run at once (a failing initializer
    # makes a Pool respawn its workers forever); the forked workers inherit it
    _init(a.run, a.renders, a.fit, a.real_labels, a.seed)
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        for i, (cf, img) in enumerate(pool.imap(_job, src, chunksize=2)):
            if i % 250 == 0:
                print(f"real_plate: {i}/{len(cfs)}", flush=True)
            yield cf, img


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("package", "frames"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--renders", required=True, help="render_poses.py frames/ (no sensor)")
        p.add_argument("--fit", default=None, help="sensor_sim's fit (default venue/sensor_fit.json)")
        p.add_argument("--real-labels", default=REAL_LABELS)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=4)
        if name == "package":
            p.add_argument("--scenario", required=True)
            p.add_argument("--number", type=int, required=True)
            p.add_argument("--copy", nargs="*", default=[])
            p.add_argument("--flightlogs", default=None)
        else:
            p.add_argument("--frames", required=True, help="a file of camera frames")
            p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import venue_measure
    poses = venue_measure.RunPoses(a.run)
    meta = json.load(open(os.path.join(a.run, "meta.json"), encoding="utf-8"))
    n = int(meta["video"]["frames"])
    if a.cmd == "frames":
        import cv2
        os.makedirs(a.out, exist_ok=True)
        cfs = sorted(int(x) for x in open(a.frames).read().split())
        for cf, img in composites(a, cfs):
            cv2.imwrite(os.path.join(a.out, f"{cf:06d}.png"), img)
        print(f"real_plate: {len(cfs)} composites -> {a.out}")
        return 0
    import sim_run
    cfs = list(range(poses.first, poses.first + n))
    m = argparse.Namespace(real=a.run, frames=a.renders, scenario=a.scenario, number=a.number, copy=a.copy,
                           flightlogs=a.flightlogs, frames_note=f"real_plate.py composites: {os.path.abspath(a.renders)} on "
                                                              f"{os.path.abspath(a.run)}/camera.mkv")
    sim_run.mirror(m, images=(img for _cf, img in composites(a, cfs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
