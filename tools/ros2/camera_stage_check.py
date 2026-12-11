#!/usr/bin/env python3
"""The camera stage's acceptance against Gazebo itself (2026-10-14): the stage (native/sim_camera,
tools/ros2/camera_stage.py) makes a rolling-shutter, exposed, distorted picture out of ONE global-
shutter render and its depth; here the same picture is built the slow, exact way from MANY renders
and the two are compared, at poses of a flown racing line (tools/quad/fly.py fit's flight.npz).

    python3 -s tools/ros2/camera_stage_check.py depth    --flight flight.npz --out DIR [--n 12]
    python3 -s tools/ros2/camera_stage_check.py shutter  --flight flight.npz --out DIR [--frames 8] [--bands 540] [--readout-ms 9.8]
    python3 -s tools/ros2/camera_stage_check.py exposure --flight flight.npz --out DIR [--frames 4] [--exposure-ms 1,2] [--sub 48]

  depth     the scene's ray-cast depth (what the relay's stage uses: gazebo_world.py --stage's
            triangles) against Gazebo's own depth_camera at the same poses
  shutter   THE ROLLING SHUTTER. The reference: the output picture's rows in `--bands` bands, each
            band's rows taken from a global-shutter render at that band's own time (the pose of the
            flight at t_mid + the band's row time), through the static lens map. The stage: one render
            at t_mid, its depth, the flight's body rates and velocity at t_mid. Exposure 0 in both.
            Per gate corner within the picture: the offset between the reference's and the stage's
            picture round the corner (phase correlation of a 64 px patch), and the same for the global
            shutter (no stage) to show what the stage corrects
  exposure  the exposure blur with no readout: the reference the mean, in linear light, of `--sub`
            renders over the exposure; the stage's sub-sampled warp of one render

The poses: frames of the flight where a gate is 3-6 m ahead in the picture, the fastest (speed and
body rate) first. The flight's camera is its own (tilt `cam_tilt_deg`, e.g. 25 deg up on Alex's
racing line); the world's mount is the bundle's, so each pose is turned so that the CAMERA is where
the flight puts it (the body pose R' = R_wm R_bm(world tilt)^T, p' = c - R' lever).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import camera_stage as cs  # noqa: E402
import gazebo_world  # noqa: E402
import render_poses  # noqa: E402
import sim_camera as sc  # noqa: E402

DEPTH_TOPIC = "/sim/camera/depth"


# ------------------------------------------------------------------------------- geometry ---

def R_bm(tilt):
    """The camera module's axes (optical forward, right, down) in the body (FRD), tilted up by `tilt`."""
    c, s = math.cos(tilt), math.sin(tilt)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def cv_axes(R_wm):
    """OpenCV camera axes (right, down, optical) in the world, as columns."""
    return R_wm[:, [1, 2, 0]]


class Flight:
    """flight.npz: t, x (p v q w W), the camera's tilt and lever."""

    def __init__(self, path):
        d = np.load(path, allow_pickle=True)
        self.t = d["t"]
        self.x = d["x"]
        self.tilt = math.radians(float(d["cam_tilt_deg"]))
        self.lever = np.asarray(d["cam_offset"], float)
        self.gate_p = d["gate_p"]
        self.gate_axis = d["gate_axis"]
        self.gate_label = [str(s) for s in d["gate_label"]]

    def state(self, t):
        """(p, v, R_wb, w_body) at t, ONE smooth motion between the 100 Hz samples (so the reference's
        band poses and the stage's rates and accelerations agree): the body rate linear across the
        sample interval, the attitude its integral from the interval's first sample
        (R_k exp(w_k s + (w_k+1 - w_k) s^2 / 2 dt)), the position a cubic Hermite on p and v.
        Linear interpolation of the quaternion (the first version) turns at a constant rate within
        each 10 ms and disagrees with the logged rate: it put 0.3-0.5 px into the comparison."""
        k = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2))
        dt = self.t[k + 1] - self.t[k]
        s = t - self.t[k]
        x0, x1 = self.x[k], self.x[k + 1]
        w0, w1 = x0[10:13], x1[10:13]
        w = w0 + (w1 - w0) * (s / dt)
        u = s / dt
        # forward from sample k and back from sample k+1 (the logged attitudes and rates disagree by
        # up to 0.01 deg across an interval), blended by u: continuous at both samples
        Ra = sc.quat_to_rot(x0[6:10] / np.linalg.norm(x0[6:10])) @ _rodrigues(0.5 * (w0 + w) * s)
        Rb = sc.quat_to_rot(x1[6:10] / np.linalg.norm(x1[6:10])) @ _rodrigues(-0.5 * (w + w1) * (dt - s))
        R = Ra @ _rodrigues(u * _rotvec(Ra.T @ Rb))
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        p = h00 * x0[0:3] + h10 * dt * x0[3:6] + h01 * x1[0:3] + h11 * dt * x1[3:6]
        d00, d10, d01, d11 = (6 * u ** 2 - 6 * u) / dt, 3 * u ** 2 - 4 * u + 1, (-6 * u ** 2 + 6 * u) / dt, 3 * u ** 2 - 2 * u
        v = d00 * x0[0:3] + d10 * x0[3:6] + d01 * x1[0:3] + d11 * x1[3:6]
        return p, v, R, w

    def camera(self, t):
        """(c, R_wm) of the flight's camera at t."""
        p, _v, R, _w = self.state(t)
        return p + R @ self.lever, R @ R_bm(self.tilt)

    def motion(self, t, h=0.002):
        """The camera's motion at t to second order (camera_stage.camera_motion_full, the flight's
        mount): the body rates and their rate, the velocity and the acceleration, by central
        differences over +-h."""
        _p, v, R, w = self.state(t)
        _pa, va, Ra, wa = self.state(t - h)
        _pb, vb, Rb, wb = self.state(t + h)
        return cs.camera_motion_full(w, R.T @ v, (wb - wa) / (2 * h), R.T @ ((vb - va) / (2 * h)),
                                     sc.Camera(1920, 1080, np.eye(3), [], self.tilt, self.lever))


def _rodrigues(th):
    th = np.asarray(th, float)
    n = float(np.linalg.norm(th))
    if n < 1e-15:
        return np.eye(3)
    k = th / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(n) * K + (1 - math.cos(n)) * K @ K


def _rotvec(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_rotvec()


def body_pose_for(c, R_wm, world_tilt, lever):
    """The drone model's (p, R_wb) that puts the world's camera (mount world_tilt, lever) at (c, R_wm)."""
    R_wb = R_wm @ R_bm(world_tilt).T
    return c - R_wb @ np.asarray(lever, float), R_wb


def gate_corners(bundle):
    """[(gate index, corner name, NED point)]: each opening's four inner and four outer corners."""
    import venue_assets as va
    out = []
    for i, g in enumerate(bundle["est"]["gates"]):
        p = np.asarray(g["p"], float)
        a = np.asarray(g["axis"], float)
        r = np.array([-a[1], a[0], 0.0])
        r /= np.linalg.norm(r)
        up = np.array([0.0, 0.0, -1.0])
        for name, h in (("in", va.IN_H), ("out", va.OUT_H)):
            for k, (su, sv) in enumerate(((-1, 1), (1, 1), (1, -1), (-1, -1))):
                out.append((i, f"{name}{k}", p + h * (su * r + sv * up)))
    return out


def pick_frames(fl, bundle, n, lo=3.0, hi=6.0, step=0.02):
    """Times of the flight with a gate's opening centre lo-hi m ahead of the camera, in front and
    inside the picture's middle 80 %, the fastest (speed + 0.5 m/s per rad/s of body rate) first;
    spaced at least 0.3 s apart."""
    cam = sc.Camera.for_drone("gollum")
    gates = [np.asarray(g["p"], float) for g in bundle["est"]["gates"]]
    cands = []
    for t in np.arange(fl.t[0] + 1.0, fl.t[-1] - 1.0, step):
        c, R_wm = fl.camera(t)
        Rc = cv_axes(R_wm)
        best = None
        for gi, g in enumerate(gates):
            P = Rc.T @ (g - c)
            if P[2] < 0.5:
                continue
            rng = float(np.linalg.norm(g - c))
            if not (lo <= rng <= hi):
                continue
            uv = cam.project_cv(P[None]) if hasattr(cam, "project_cv") else None
            x, y = P[0] / P[2], P[1] / P[2]
            u, v = cam.K[0, 0] * x + cam.K[0, 2], cam.K[1, 1] * y + cam.K[1, 2]
            if 0.1 * cam.width < u < 0.9 * cam.width and 0.1 * cam.height < v < 0.9 * cam.height:
                best = (gi, rng)
                break
        if best is None:
            continue
        _p, v, _R, w = fl.state(t)
        cands.append((float(np.linalg.norm(v)) + 0.5 * float(np.linalg.norm(w)), float(t), best))
    cands.sort(reverse=True)
    out = []
    for sc_, t, b in cands:
        if all(abs(t - u) >= 0.3 for u, _ in out):
            out.append((t, b))
        if len(out) >= n:
            break
    return sorted(out)


# ------------------------------------------------------------------------------- Gazebo ---

class Probe(render_poses.Renderer):
    """render_poses.Renderer with the depth camera's pictures too."""

    def __init__(self, world, log, gpu="NVIDIA", partition=None):
        super().__init__(world, log, gpu, partition)
        from gz.msgs10.image_pb2 import Image
        self.latest_depth = None

        def on_depth(m):
            t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
            with self.lock:
                self.latest_depth = (t, m.width, m.height, m.data)
        self.node.subscribe(Image, DEPTH_TOPIC, on_depth)

    def capture_both(self, p, R_wb, settle_s):
        self.wait(lambda: self.put(p, R_wb), "set_pose acknowledgement")
        self.wait(lambda: self.sim_t is not None, "Gazebo's clock")
        t_set = self.sim_t

        def ready():
            with self.lock:
                a, b = self.latest, self.latest_depth
            if a is None or b is None or a[0] < t_set + settle_s or b[0] != a[0]:
                return None
            return a, b
        (t, w, h, data), (_t2, w2, h2, d2) = self.wait(ready, "a picture and a depth after the pose")
        return t, np.frombuffer(data, np.uint8).reshape(h, w, 3), np.frombuffer(d2, np.float32).reshape(h2, w2)


def world_text(bundle, look, camera_hz, depth):
    text = gazebo_world.make(bundle, look, stage=True)
    fps = gazebo_world.camera(bundle)[7]
    text = text.replace(f"<update_rate>{fps}</update_rate>", f"<update_rate>{camera_hz:g}</update_rate>")
    if depth:
        i = text.index('<sensor name="camera" type="camera">')
        j = text.index("</sensor>", i) + len("</sensor>")
        block = text[i:j]
        d = (block.replace('<sensor name="camera" type="camera">', '<sensor name="depth" type="depth_camera">')
             .replace("/sim/camera/image_raw", DEPTH_TOPIC).replace("<format>R8G8B8</format>", "<format>R_FLOAT32</format>"))
        text = text[:j] + "\n" + d + text[j:]
    return text


def open_world(a, depth):
    import tempfile
    bundle_path = render_poses.make_bundle(os.path.join(a.out, "bundle.json"), "gollum")
    bundle = json.load(open(bundle_path, encoding="utf-8"))
    world = os.path.join(a.out, "world.sdf")
    open(world, "w", encoding="utf-8", newline="\n").write(world_text(bundle, a.look, a.camera_hz, depth))
    part = a.slot
    r = Probe(world, os.path.join(a.out, "gz.log"), a.gpu, part) if depth else render_poses.Renderer(world, os.path.join(a.out, "gz.log"), a.gpu, part)
    return bundle, r


# ---------------------------------------------------------------------------------- depth ---

def cmd_depth(a):
    fl = Flight(a.flight)
    bundle, r = open_world(a, depth=True)
    cam = sc.Camera.from_bundle(bundle)
    G = cs.GpuCameraStage(cam, scene=gazebo_world.stage_scene(bundle, a.look))
    rows = []
    try:
        frames = pick_frames(fl, bundle, a.n, lo=2.0, hi=15.0)
        for t, (gi, rng) in frames:
            c, R_wm = fl.camera(t)
            p, R_wb = body_pose_for(c, R_wm, cam.tilt, cam.lever)
            _ts, rgb, zg = r.capture_both(p, R_wb, a.settle_s)
            zs = G.scene_depth(cv_axes(R_wm), c)
            ok = np.isfinite(zg) & (zg > 0) & (zg < 150) & (zs < 150)
            rel = np.abs(zs - zg) / np.maximum(zg, 1e-6)
            near = ok & (zg < 20)
            from scipy.ndimage import binary_dilation
            step = np.abs(np.diff(zg, axis=0, prepend=zg[:1])) + np.abs(np.diff(zg, axis=1, prepend=zg[:, :1]))
            edge = binary_dilation(step > 0.05 * np.maximum(zg, 0.1), iterations=2)
            inner = near & ~edge
            row = dict(t=round(t, 3), gate=gi, range_m=round(rng, 2), near_px=int(near.sum()),
                       rel_med=float(np.median(rel[inner])) if inner.any() else None,
                       rel_p99=float(np.quantile(rel[inner], 0.99)) if inner.any() else None,
                       frac_over_1pct=float((rel[inner] > 0.01).mean()) if inner.any() else None,
                       frac_over_1pct_with_edges=float((rel[near] > 0.01).mean()) if near.any() else None,
                       sky_agree=float(((zg >= 150) == (zs >= 150)).mean()))
            rows.append(row)
            print(json.dumps(row), flush=True)
            if len(rows) == 1:
                import cv2
                vis = np.concatenate([np.clip(zg, 0, 20), np.clip(zs, 0, 20)], 1) / 20 * 255
                cv2.imwrite(os.path.join(a.out, "depth_gazebo_vs_scene.png"), vis.astype(np.uint8))
    finally:
        r.close()
    json.dump(rows, open(os.path.join(a.out, "depth.json"), "w"), indent=1)


# -------------------------------------------------------------------------------- shutter ---

def patch_shift(A, B, u, v, half=32):
    """B's offset from A (px: B = A moved by d) round (u, v), by phase correlation of grey patches;
    None outside the picture or on a flat patch."""
    import cv2
    u, v = int(round(u)), int(round(v))
    H, W = A.shape[:2]
    if not (half <= u < W - half and half <= v < H - half):
        return None
    ga = cv2.cvtColor(A[v - half:v + half, u - half:u + half], cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(B[v - half:v + half, u - half:u + half], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if ga.std() < 4:
        return None
    win = cv2.createHanningWindow((2 * half, 2 * half), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ga, gb, win)
    return dx, dy, resp


def corners_in_view(stage, bundle, c, R_wm, omega, vel, sh, mo=None):
    """[(gate, name, range, u, v)] of the corners the output shows at their own row time."""
    Rc = cv_axes(R_wm)
    W, H, f, cx, cy, _ = stage.render
    out = []
    for gi, name, X in gate_corners(bundle):
        P = Rc.T @ (X - c)
        if P[2] < 0.3:
            continue
        uv = np.array([[f * P[0] / P[2] + cx, f * P[1] / P[2] + cy]])
        q = stage.forward_points(uv, np.array([P[2]]), omega, vel, sh, 0.0, mo and mo["alpha"], mo and mo["accel"])[0]
        if np.all(np.isfinite(q)) and 0 <= q[0] < stage.cam.width and 0 <= q[1] < stage.cam.height:
            out.append((gi, name, float(np.linalg.norm(X - c)), float(q[0]), float(q[1])))
    return out


def cmd_shutter(a):
    import cv2
    fl = Flight(a.flight)
    bundle, r = open_world(a, depth=False)
    cam = sc.Camera.from_bundle(bundle)
    S = cs.CameraStage(cam)
    G = cs.GpuCameraStage(cam, scene=gazebo_world.stage_scene(bundle, a.look))
    Hout = cam.height
    R = a.readout_ms * 1e-3
    sh = cs.shutter(readout_ms=a.readout_ms, exposure_ms=0.0)
    edges = np.linspace(0, Hout, a.bands + 1).round().astype(int)
    rows, sheets = [], []
    lut = cs.native().linear_lut(1.2411892385014884, 0.0153126705853613)
    try:
        frames = pick_frames(fl, bundle, a.frames)
        for fi, (t, (gi, rng)) in enumerate(frames):
            t0 = time.time()
            # the stage: one render at t, the scene's depth, the motion at t
            c, R_wm = fl.camera(t)
            p, R_wb = body_pose_for(c, R_wm, cam.tilt, cam.lever)
            _ts, rgb = r.capture(p, R_wb, a.settle_s)
            render = rgb[..., ::-1].copy()
            mo = fl.motion(t)
            omega, vel = mo["omega"], mo["v"]
            G.scene_depth(cv_axes(R_wm), c)
            stage_img, _tap, st = G.frame(render, omega, vel, sh, None, 0, tap_width=0,
                                          alpha_c=None if a.first_order else mo["alpha"], accel_c=None if a.first_order else mo["accel"])
            gs_img = cv2.remap(render, S.map_x, S.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            # the reference: each band from its own render
            ref = np.zeros_like(stage_img)
            ref_path = os.path.join(a.reuse_reference or a.out, f"t{t:07.3f}_reference.png")
            reuse = bool(a.reuse_reference) and os.path.exists(ref_path)
            if reuse:
                ref = cv2.imread(ref_path)
            for b in ([] if reuse else range(a.bands)):
                r0, r1 = edges[b], edges[b + 1]
                vm = 0.5 * (r0 + r1 - 1)
                tau = ((vm + 0.5) / Hout - 0.5) * R
                cb, Rb = fl.camera(t + tau)
                pb, Rwb = body_pose_for(cb, Rb, cam.tilt, cam.lever)
                _tb, rgbb = r.capture(pb, Rwb, a.settle_s)
                band = cv2.remap(rgbb[..., ::-1].copy(), S.map_x[r0:r1], S.map_y[r0:r1], cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT)
                ref[r0:r1] = band
            cs_ = corners_in_view(S, bundle, c, R_wm, omega, vel, sh, None if a.first_order else mo)
            per = []
            for g, name, rg, u, v in cs_:
                d_st = patch_shift(ref, stage_img, u, v)
                d_gs = patch_shift(ref, gs_img, u, v)
                if d_st is None or d_gs is None or d_st[2] < a.min_response:
                    continue
                per.append(dict(gate=g, corner=name, range_m=round(rg, 2), u=round(u, 1), v=round(v, 1),
                                stage_px=round(math.hypot(d_st[0], d_st[1]), 3), stage_resp=round(d_st[2], 3),
                                gs_px=round(math.hypot(d_gs[0], d_gs[1]), 3)))
            _p, vv, _R, ww = fl.state(t)
            row = dict(t=round(t, 3), gate=gi, range_m=round(rng, 2), speed=round(float(np.linalg.norm(vv)), 2),
                       rate_dps=round(math.degrees(float(np.linalg.norm(ww))), 1), bands=a.bands, readout_ms=a.readout_ms,
                       holes=st["holes"], corners=per, s=round(time.time() - t0, 1))
            rows.append(row)
            e = [x["stage_px"] for x in per]
            g = [x["gs_px"] for x in per]
            print(f"t {t:.2f}: {row['speed']} m/s, {row['rate_dps']} deg/s, gate {gi} at {rng:.1f} m: {len(per)} corners, "
                  f"stage median {np.median(e) if e else float('nan'):.3f} max {max(e) if e else float('nan'):.3f} px; "
                  f"global shutter median {np.median(g) if g else float('nan'):.2f} max {max(g) if g else float('nan'):.2f} px "
                  f"({row['s']} s)", flush=True)
            cv2.imwrite(os.path.join(a.out, f"t{t:07.3f}_reference.png"), ref)
            cv2.imwrite(os.path.join(a.out, f"t{t:07.3f}_stage.png"), stage_img)
            cv2.imwrite(os.path.join(a.out, f"t{t:07.3f}_global_shutter.png"), gs_img)
    finally:
        r.close()
    json.dump(rows, open(os.path.join(a.out, "shutter.json"), "w"), indent=1)
    allc = [c for row in rows for c in row["corners"]]
    if allc:
        e = np.array([c["stage_px"] for c in allc])
        g = np.array([c["gs_px"] for c in allc])
        near = np.array([3.0 <= c["range_m"] <= 6.0 for c in allc])
        print(f"shutter: {len(allc)} corners on {len(rows)} frames: stage median {np.median(e):.3f}, p90 {np.quantile(e, .9):.3f}, "
              f"max {e.max():.3f} px; at 3-6 m ({near.sum()}): median {np.median(e[near]) if near.any() else float('nan'):.3f}, "
              f"max {e[near].max() if near.any() else float('nan'):.3f} px; the global shutter's median {np.median(g):.2f}, max {g.max():.2f} px")


# ------------------------------------------------------------------------------- exposure ---

def cmd_exposure(a):
    import cv2
    fl = Flight(a.flight)
    bundle, r = open_world(a, depth=False)
    cam = sc.Camera.from_bundle(bundle)
    S = cs.CameraStage(cam)
    G = cs.GpuCameraStage(cam, scene=gazebo_world.stage_scene(bundle, a.look))
    gamma, beta = 1.2411892385014884, 0.0153126705853613
    lut = np.asarray(cs.native().linear_lut(gamma, beta), np.float32)
    rows = []
    try:
        frames = pick_frames(fl, bundle, a.frames)
        for t, (gi, rng) in frames:
            c, R_wm = fl.camera(t)
            p, R_wb = body_pose_for(c, R_wm, cam.tilt, cam.lever)
            _ts, rgb = r.capture(p, R_wb, a.settle_s)
            render = rgb[..., ::-1].copy()
            mo = fl.motion(t)
            omega, vel = mo["omega"], mo["v"]
            G.scene_depth(cv_axes(R_wm), c)
            for T_ms in [float(x) for x in a.exposure_ms.split(",")]:
                sh = cs.shutter(readout_ms=0.0, exposure_ms=T_ms)
                stage_img, _tap, st = G.frame(render, omega, vel, sh, None, 0, tap_width=0, alpha_c=mo["alpha"], accel_c=mo["accel"])
                acc = np.zeros((cam.height, cam.width, 3), np.float64)
                for k in range(a.sub):
                    e = -T_ms * 1e-3 / 2 + T_ms * 1e-3 * k / (a.sub - 1)
                    ck, Rk = fl.camera(t + e)
                    pk, Rwb = body_pose_for(ck, Rk, cam.tilt, cam.lever)
                    _tk, rgbk = r.capture(pk, Rwb, a.settle_s)
                    img = cv2.remap(rgbk[..., ::-1].copy(), S.map_x, S.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    acc += lut[img]
                ref = cs.native().to_uint8((acc / a.sub).astype(np.float32), gamma, beta)
                sharp = cv2.remap(render, S.map_x, S.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                d_stage = np.abs(stage_img.astype(int) - ref.astype(int))
                d_sharp = np.abs(sharp.astype(int) - ref.astype(int))
                # the comparison's floor: the stage with no exposure against the same render through
                # cv2.remap (the stage interpolates in linear light, the remap in display values)
                still, _t, _s = G.frame(render, omega, vel, cs.shutter(readout_ms=0.0, exposure_ms=0.0), None, 0, tap_width=0,
                                        alpha_c=mo["alpha"], accel_c=mo["accel"])
                d_floor = np.abs(still.astype(int) - sharp.astype(int))
                # where the reference's blur changed the picture: the gradient of the sharp picture
                gx = cv2.Sobel(cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)
                gy = cv2.Sobel(cv2.cvtColor(sharp, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1)
                edge = np.hypot(gx, gy) > 60
                row = dict(t=round(t, 3), exposure_ms=T_ms, travel_px=round(st["L_px"], 2), n_sub=st["n_sub"],
                           stage_mad_edges=float(d_stage[edge].mean()), sharp_mad_edges=float(d_sharp[edge].mean()),
                           floor_mad_edges=float(d_floor[edge].mean()),
                           stage_p99=float(np.quantile(d_stage, 0.99)), sharp_p99=float(np.quantile(d_sharp, 0.99)),
                           edge_px=int(edge.sum()))
                rows.append(row)
                print(json.dumps(row), flush=True)
                cv2.imwrite(os.path.join(a.out, f"t{t:07.3f}_exp{T_ms:g}ms_reference.png"), ref)
                cv2.imwrite(os.path.join(a.out, f"t{t:07.3f}_exp{T_ms:g}ms_stage.png"), stage_img)
    finally:
        r.close()
    json.dump(rows, open(os.path.join(a.out, "exposure.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("depth", "shutter", "exposure"):
        s = sub.add_parser(name)
        s.add_argument("--flight", required=True, help="tools/quad/fly.py fit's flight.npz")
        s.add_argument("--out", required=True)
        s.add_argument("--look", choices=gazebo_world.LOOKS, default="venue")
        s.add_argument("--camera-hz", type=float, default=60.0)
        s.add_argument("--settle-s", type=float, default=0.05)
        s.add_argument("--gpu", default="NVIDIA")
        s.add_argument("--slot", default=None, help="the gz-transport partition: a committed slot of tools/ros2/sim_isolation.yaml (render0..render31); default: the default partition. Two gz sims at once need two slots")
        if name == "depth":
            s.add_argument("--n", type=int, default=12)
        if name == "shutter":
            s.add_argument("--frames", type=int, default=8)
            s.add_argument("--bands", type=int, default=540)
            s.add_argument("--readout-ms", type=float, default=cs.READOUT_MS)
            s.add_argument("--reuse-reference", default=None,
                           help="a DIR of an earlier run's references (same flight, frames, bands and readout): no band renders")
            s.add_argument("--first-order", action="store_true", help="the stage's motion constant over the frame (no alpha, no accel)")
            s.add_argument("--min-response", type=float, default=0.3, help="a corner's phase correlation weaker than this is not counted")
        if name == "exposure":
            s.add_argument("--frames", type=int, default=4)
            s.add_argument("--exposure-ms", default="1,2")
            s.add_argument("--sub", type=int, default=48)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    return {"depth": cmd_depth, "shutter": cmd_shutter, "exposure": cmd_exposure}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
