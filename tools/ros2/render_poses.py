#!/usr/bin/env python3
"""Gazebo's pictures at a recorded run's poses: the real camera put where the board believed it
was at every camera frame, so the sim's frames line up one for one with the flight's.

    python3 -s tools/ros2/render_poses.py --run RUN --out DIR [--look venue] [--step 1] [--frames LO:HI]

writes DIR/frames/<camera frame>.png (the distorted 1920 x 1080 picture, named by CAMERA frame:
tools/replay/v1pv2_frames.py --frames-dir reads exactly this), DIR/poses.csv (frame, t_cap, the
pose rendered) and DIR/labels_sim_<scenario>.parquet + truth.csv (gt_corners.Labeller at the same
poses: the sim's ground truth, exact).

THE POSE. venue_measure.RunPoses: est.csv interpolated to each frame's capture time
(camera_frame stamp + meta args.cam_dt_ms; position linear, roll/pitch/yaw linear with yaw
unwrapped); a frame before the estimate's first record takes that record (the drone on the pad
before the estimator started: 0185's first 112 frames). The board's estimate, not the truth -- the real frame and the sim frame differ by the
estimate's error (0.2-0.5 m in hover, CLAUDE.md), which the parity tables carry.

THE CAMERA'S TILT. The world's mount is the calibration file's (Gollum -2.2 deg); the run flew
the tilt its pad measured (meta camera_pitch.tilt_deg: 0185 +1.27). The difference d is put into
the rendered body pose -- R' = R Ry(d), p' = p + R lever - R' lever -- so the camera's centre and
axis are the run's, exactly, with the world unchanged.

THE CAMERA STAGE (`--stage`, 2026-10-14). The world renders the stage's wider pinhole
(gazebo_world.make stage=True) and each picture goes through tools/ros2/camera_stage.py's GPU stage
instead of the distort map: the lens, the rolling shutter (--stage-readout-ms, 9.8) and the
exposure (--stage-exposure-ms, default camera_stage.EXPOSURE_MS: 2 ms, the flown pin, since 2026-10-18; 3.5 ms for part of 2026-12-06; 0.1 before) over the camera's motion at the frame -- the estimate's rates
and velocity by central differences over +-5 ms of the capture time, first order (the estimate's
attitude is linear between records, so its second difference is noise) -- with the scene's depth
ray-cast from the stage scene, then the sensor model (camera_stage.sensor_dict: the PSF, a_pre, the
chroma blur; 4:2:0 off by default, --stage-yuv420 on, because sim_run.py's H.264 is 4:2:0 itself).
The labels stay the global-shutter projection at t_cap, the middle row's time.

THE TIMING. Gazebo runs headless at real time with the camera at --camera-hz; each frame: the
drone set (set_pose, acknowledged), then the first picture stamped --settle-s of sim time after
the acknowledgement is taken (render_poses checks this on the first frames: the picture at
settle 0.25 s must equal the one at the default).
"""
import argparse
import csv
import json
import math
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import gazebo_world  # noqa: E402
import gt_corners  # noqa: E402
import sim_camera as sc  # noqa: E402
import venue_measure  # noqa: E402


def make_bundle(path, drone):
    runs = tempfile.mkdtemp(prefix="render_runs_")
    subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", path, "--", "--drone", drone, "--fake",
                    "--profile", "gazebo", "--runs-dir", runs], check=True, cwd=REPO,
                   stdout=subprocess.DEVNULL)
    return path


def _poser(conn, partition):
    """A process of its own for set_pose: gz-transport's Python request() holds the GIL while it
    waits, and a subscription callback in the same process (the camera's) needs the GIL to run on
    the transport thread that would deliver the reply -- they deadlock until the timeout."""
    import gz_child
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.pose_pb2 import Pose
    node = gz_child.node(partition)
    while True:
        m = conn.recv()
        if m is None:
            return
        p, q = m
        req = Pose()
        req.name = "drone"
        req.position.x, req.position.y, req.position.z = p[0], -p[1], -p[2]
        req.orientation.w, req.orientation.x, req.orientation.y, req.orientation.z = q[0], q[1], -q[2], -q[3]
        ok, rep = node.request(f"/world/{gazebo_world.WORLD}/set_pose", req, Pose, Boolean, 2000)
        conn.send(bool(ok and rep.data))


def ry(d):
    c, s = math.cos(d), math.sin(d)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


class Renderer:
    """gz sim (server, headless rendering) and a gz-transport subscription to the camera."""

    def __init__(self, world_sdf, log_path, gpu="NVIDIA", partition=None):
        import gz_child
        self.log = open(log_path, "w")
        self.proc = gz_child.popen(["gz", "sim", "-s", "-r", "--headless-rendering", world_sdf], gpu=gpu, partition=partition,
                                   stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        from gz.msgs10.clock_pb2 import Clock
        from gz.msgs10.image_pb2 import Image
        self.node = gz_child.node(partition)
        self.sim_t = None
        self.lock = threading.Lock()
        self.latest = None          # (stamp, w, h, bytes)

        def on_clock(m):
            self.sim_t = m.sim.sec + m.sim.nsec * 1e-9

        def on_image(m):
            t = m.header.stamp.sec + m.header.stamp.nsec * 1e-9
            with self.lock:
                self.latest = (t, m.width, m.height, m.data)
        self.node.subscribe(Clock, "/clock", on_clock)
        self.node.subscribe(Image, "/sim/camera/image_raw", on_image)
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.poser = ctx.Process(target=_poser, args=(child, partition), daemon=True)
        self.poser.start()

    def wait(self, cond, what, timeout=120.0):
        t0 = time.time()
        while True:
            v = cond()
            if v:
                return v
            if self.proc.poll() is not None:
                raise RuntimeError(f"render_poses: gz sim ended (exit {self.proc.returncode}) waiting for {what}")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"render_poses: no {what} after {timeout:.0f} s")
            time.sleep(0.002)

    def put(self, p, R_wb):
        self.conn.send(([float(x) for x in p], [float(x) for x in sc.rot_to_quat(R_wb)]))
        return self.conn.recv()

    def capture(self, p, R_wb, settle_s, after=None):
        """The RGB picture (H, W, 3) rendered settle_s of sim time after the pose was acknowledged. `after` (a
        picture stamp, sim s): also no picture stamped before after + settle_s -- the clock as last received lags
        on a loaded machine, and a picture already held could pass for one of this pose
        (tools/sim_racing/rendered_line.capture_agreed)."""
        self.wait(lambda: self.put(p, R_wb), "set_pose acknowledgement")
        self.wait(lambda: self.sim_t is not None, "Gazebo's clock")
        t_set = self.sim_t if after is None else max(self.sim_t, after)

        def ready():
            with self.lock:
                L = self.latest
            return L if (L is not None and L[0] >= t_set + settle_s) else None
        t, w, h, data = self.wait(ready, "a picture after the pose")
        return t, np.frombuffer(data, np.uint8).reshape(h, w, 3)

    def close(self):
        try:
            self.conn.send(None)
            self.poser.join(5)
        except (OSError, BrokenPipeError):
            pass
        try:
            os.killpg(self.proc.pid, signal.SIGINT)
            self.proc.wait(10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.log.close()


def exposure_motion(poses, cam, t_cap, t_exp):
    """(omega_c rad/s, v_c m/s) of the camera over [t_cap - t_exp/2, t_cap + t_exp/2], OpenCV camera
    frame at the exposure midpoint, in blur.py's convention (a static point P at tau = 0 has camera
    coordinates R(omega_c tau)^T (P - v_c tau) at tau): constant rates between the two ends."""
    h = max(t_exp, 1e-3) / 2.0
    p0 = poses.at_time(t_cap - h, clamp=True)
    p1 = poses.at_time(t_cap + h, clamp=True)
    pm = poses.at_time(t_cap, clamp=True)
    Rm = cam.R_world_cv(pm[2])
    R0, R1 = Rm.T @ cam.R_world_cv(p0[2]), Rm.T @ cam.R_world_cv(p1[2])   # camera(t) -> camera(mid)
    w = rotvec(R1 @ R0.T) / (2 * h)
    v = Rm.T @ (cam.centre(p1[1], p1[2]) - cam.centre(p0[1], p0[2])) / (2 * h)
    return w, v


def rotvec(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(c)
    if th < 1e-12:
        return np.zeros(3)
    k = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return k * th


def rodrigues(r):
    th = float(np.linalg.norm(r))
    if th < 1e-15:
        return np.eye(3)
    k = r / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * Kx + (1 - math.cos(th)) * Kx @ Kx


def smear_px(cam, omega_c, v_c, t_exp, z):
    """L_max: the largest image displacement over the exposure, on a 16 x 9 grid of the picture at
    depth z (rotation needs none; translation at the nearest gate in view)."""
    u, v = np.meshgrid(np.linspace(0, cam.width - 1, 16), np.linspace(0, cam.height - 1, 9))
    xy = cam.undistort_norm(np.stack([(u.ravel() - cam.K[0, 2]) / cam.K[0, 0],
                                      (v.ravel() - cam.K[1, 2]) / cam.K[1, 1]], -1))
    P = np.concatenate([xy, np.ones((len(xy), 1))], 1) * z
    out = []
    for tau in (-t_exp / 2, t_exp / 2):
        Rt = rodrigues(omega_c * tau)
        Q = (P - v_c * tau) @ Rt                      # R^T (P - v tau), as row vectors
        qd = cam.distort_norm(Q[:, :2] / Q[:, 2:3])
        out.append(np.stack([qd[:, 0] * cam.K[0, 0] + cam.K[0, 2], qd[:, 1] * cam.K[1, 1] + cam.K[1, 2]], -1))
    return float(np.max(np.linalg.norm(out[1] - out[0], axis=1)))


N_SUB_MIN, N_SUB_MAX, STEP_PX = 2, 16, 0.5


def exposure(r, poses, cam, t_cap, t_exp, d, lever, mx, my, settle_s, ranges=(), sensor=None):
    """One frame: N = clamp(ceil(L_max / 0.5 px), 2, 16) sub-poses evenly over [t_cap - t_exp/2,
    t_cap + t_exp/2] (inclusive, as blur.py spaces its taus), each rendered and distorted, averaged
    in linear light (sensor_sim.to_linear: the camera's T), then the sensor (or T straight back).
    t_exp 0: the one pose at t_cap. Returns (BGR uint8, N, L_max)."""
    import cv2
    import sensor_sim
    if t_exp > 0:
        w, v = exposure_motion(poses, cam, t_cap, t_exp)
        z = max(2.0, min([x for x in ranges if x and np.isfinite(x)] or [8.0]))
        L = smear_px(cam, w, v, t_exp, z)
        n = int(min(N_SUB_MAX, max(N_SUB_MIN, math.ceil(L / STEP_PX))))
        taus = np.linspace(-t_exp / 2, t_exp / 2, n)
    else:
        L, n, taus = 0.0, 1, np.zeros(1)
    acc = None
    for tau in taus:
        _t, p, R, _armed = poses.at_time(t_cap + tau, clamp=True)
        R2 = R @ ry(d)
        p2 = p + R @ lever - R2 @ lever
        _ti, rgb = r.capture(p2, R2, settle_s)
        img = cv2.remap(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mx, my, cv2.INTER_LINEAR)
        lin = sensor_sim.to_linear(img).astype(np.float32)
        acc = lin if acc is None else acc + lin
    acc /= len(taus)
    out = sensor.apply_linear(acc) if sensor is not None else sensor_sim.to_uint8(acc)
    return out, n, L


def stage_frame(G, r, poses, cam_run, cam_file, t_cap, p, R, d, settle_s, sh, sensor, frame):
    """One frame through the camera stage: the render at the pose at t_cap (the run's camera put
    in the world's mount, as the sharp path does), the scene's depth from the run's camera, the
    motion over +-5 ms of t_cap (exposure_motion), the stage."""
    R2 = R @ ry(d)
    p2 = p + R @ cam_file.lever - R2 @ cam_file.lever
    _t, rgb = r.capture(p2, R2, settle_s)
    G.scene_depth(cam_run.R_world_cv(R), cam_run.centre(p, R))
    w, v = exposure_motion(poses, cam_run, t_cap, 0.010)
    img, _tap, st = G.frame(rgb[..., ::-1].copy(), w, v, sh, sensor, frame=frame, tap_width=0)
    return img, st


def top_rate(poses, cfs, n):
    """The n frames whose estimate turns fastest (|omega| over +-5 ms of the capture time), by rate."""
    rate = []
    for cf in cfs:
        t = poses.t_cap(cf)
        if t is None:
            continue
        p0, p1 = poses.at_time(t - 0.005), poses.at_time(t + 0.005)
        if p0 is None or p1 is None:
            continue
        rate.append((float(np.linalg.norm(rotvec(p1[2] @ p0[2].T))) / 0.01, cf))
    rate.sort(reverse=True)
    return sorted(cf for _w, cf in rate[:n])


def writer(q, errors):
    import cv2
    while True:
        item = q.get()
        if item is None:
            return
        path, img = item
        if not cv2.imwrite(path, img):
            errors.append(path)


def main(argv=None):
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the recorded run (meta.json, csv/est.csv, csv/camera_frame.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drone", default="gollum")
    ap.add_argument("--look", choices=gazebo_world.LOOKS, default="venue")
    ap.add_argument("--venue", default=gazebo_world.VENUE_DIR)
    ap.add_argument("--step", type=int, default=1, help="every Nth camera frame")
    ap.add_argument("--frames", default=None, help="LO:HI camera frames (default: the run's video, file frames 0..N)")
    ap.add_argument("--camera-hz", type=float, default=60.0)
    ap.add_argument("--settle-s", type=float, default=0.05)
    ap.add_argument("--scenario", default=None)
    ap.add_argument("--gpu", default="NVIDIA")
    ap.add_argument("--slot", default=None, help="the gz-transport partition: a committed slot of tools/ros2/sim_isolation.yaml (render0..render31); default: the default partition. Two gz sims at once need two slots")
    ap.add_argument("--no-signs", action="store_true", help="the venue look without its floor signs")
    ap.add_argument("--t-exp-ms", type=float, default=0.0,
                    help="motion blur: N sub-poses over the exposure, averaged in linear light (0: one pose, sharp)")
    ap.add_argument("--sensor", default=None, help="sensor_sim.py's fit (PSF, noise, T); default none")
    ap.add_argument("--seed", type=int, default=0, help="the sensor noise's seed")
    ap.add_argument("--frames-list", default=None, help="a file of camera frames to render (instead of --frames)")
    ap.add_argument("--top-rate", type=int, default=0, help="only the N frames the estimate turns fastest at")
    ap.add_argument("--stage", action="store_true", help="the camera stage (camera_stage.py, GPU) in place of the distort map")
    ap.add_argument("--stage-readout-ms", type=float, default=None, help="the stage's readout (default camera_stage.READOUT_MS)")
    ap.add_argument("--stage-exposure-ms", type=float, default=None, help="the stage's exposure (default camera_stage.EXPOSURE_MS)")
    ap.add_argument("--stage-no-sensor", action="store_true", help="the stage without the sensor model")
    ap.add_argument("--stage-yuv420", action="store_true", help="the sensor's 4:2:0 on (off: the package's H.264 does it)")
    ap.add_argument("--resume", action="store_true", help="keep the pictures already in DIR/frames (the poses and labels are redone)")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    poses = venue_measure.RunPoses(a.run)
    meta = json.load(open(os.path.join(a.run, "meta.json"), encoding="utf-8"))
    n_file = int(meta["video"]["frames"])
    if a.frames:
        lo, hi = (int(x) for x in a.frames.split(":"))
    else:
        lo, hi = poses.first, poses.first + n_file
    cfs = list(range(lo, hi, a.step))
    if a.frames_list:
        cfs = sorted(int(x) for x in open(a.frames_list).read().split())
    if a.top_rate:
        cfs = top_rate(poses, cfs, a.top_rate)
        with open(os.path.join(a.out, "frames_top_rate.txt"), "w") as fh:
            fh.write("\n".join(str(c) for c in cfs) + "\n")
    bundle_path = make_bundle(os.path.join(a.out, "bundle.json"), a.drone)
    bundle = json.load(open(bundle_path, encoding="utf-8"))
    cam_file = sc.Camera.from_bundle(bundle)               # the world's mount (the file's tilt)
    d = math.radians(poses.tilt_deg) - cam_file.tilt
    cam_run = sc.Camera(cam_file.width, cam_file.height, cam_file.K, cam_file.dist, math.radians(poses.tilt_deg),
                        cam_file.lever)
    text = gazebo_world.make(bundle, a.look, a.venue, signs=not a.no_signs, stage=a.stage)
    fps = gazebo_world.camera(bundle)[7]
    text = text.replace(f"<update_rate>{fps}</update_rate>", f"<update_rate>{a.camera_hz:g}</update_rate>")
    world = os.path.join(a.out, "world.sdf")
    open(world, "w", encoding="utf-8", newline="\n").write(text)
    G = sh = st_sensor = None
    st_rows = []
    if a.stage:
        if a.t_exp_ms > 0 or a.sensor:
            raise SystemExit("render_poses: --stage has its own exposure and sensor (--stage-exposure-ms, --stage-no-sensor)")
        import camera_stage as cs
        render = cam_file.render_pinhole(margin_deg=cs.STAGE_MARGIN_DEG)
        G = cs.GpuCameraStage(cam_file, render=render, scene=gazebo_world.stage_scene(bundle, a.look, a.venue, not a.no_signs))
        sh = cs.shutter(readout_ms=cs.READOUT_MS if a.stage_readout_ms is None else a.stage_readout_ms,
                        exposure_ms=cs.EXPOSURE_MS if a.stage_exposure_ms is None else a.stage_exposure_ms)
        st_sensor = None if a.stage_no_sensor else cs.sensor_dict(seed=a.seed, yuv420=a.stage_yuv420)
        print(f"render_poses: the camera stage: render {render[0]} x {render[1]}, readout {sh['readout_s'] * 1e3:g} ms, "
              f"exposure {sh['exposure_s'] * 1e3:g} ms, sensor {'off' if st_sensor is None else st_sensor['source']}"
              f"{' with 4:2:0' if a.stage_yuv420 else ''}", flush=True)
        mx = my = None
    else:
        render = cam_file.render_pinhole()
        mx, my = cam_file.distort_map(render)
    labeller = gt_corners.Labeller(cam_run, gt_corners.load_gates())
    q, errors = queue.Queue(maxsize=64), []
    threads = [threading.Thread(target=writer, args=(q, errors), daemon=True) for _ in range(4)]
    for t in threads:
        t.start()
    r = Renderer(world, os.path.join(a.out, "gz.log"), a.gpu, partition=a.slot)
    rows, label_rows, n_lab, sub_rows = [], [], 0, []
    t_exp = a.t_exp_ms * 1e-3
    sensor = None
    if a.sensor:
        import sensor_sim
        sensor = sensor_sim.Sensor.load(a.sensor, seed=a.seed)
    sha = gt_corners.calib_sha1(os.path.join(REPO, "calibration", a.drone, "camera_intrinsics.json"))
    scen = a.scenario or ("sim_" + os.path.basename(os.path.normpath(a.run)))
    t_wall = time.time()
    try:
        r.wait(lambda: r.latest is not None, "the first picture", timeout=180.0)
        checked = False
        for i, cf in enumerate(cfs):
            pr = poses.at(cf, clamp=True)
            if pr is None:
                continue
            t_cap, p, R, armed = pr
            out_png = os.path.join(a.out, "frames", f"{cf:06d}.png")
            rows.append([cf, f"{t_cap!r}", *p.tolist(), *sc.rot_to_quat(R).tolist(), int(armed)])
            gates_out = labeller.frame(lambda t, p=p, R=R: (p, R), t_cap)
            label_rows += gt_corners.label_rows(cf - poses.first, gates_out, scen, a.drone, sha, "train")
            n_lab += len(gates_out)
            if a.resume and os.path.exists(out_png):
                continue
            if G is not None:
                img, st = stage_frame(G, r, poses, cam_run, cam_file, t_cap, p, R, d, a.settle_s, sh, st_sensor, cf)
                st_rows.append([cf, st.get("n_sub"), round(float(st.get("L_px", 0.0)), 3), st.get("holes"), st.get("unrecorded")])
                q.put((out_png, img))
                if i % 200 == 0:
                    print(f"render_poses: {i}/{len(cfs)} frames ({(time.time() - t_wall) / max(i, 1) * 1e3:.0f} ms each)",
                          flush=True)
                continue
            if t_exp > 0 or sensor is not None:
                img, n_sub, L = exposure(r, poses, cam_run, t_cap, t_exp, d, cam_file.lever, mx, my, a.settle_s,
                                         ranges=[g["range_outer"] for g in gates_out], sensor=sensor)
                sub_rows.append([cf, n_sub, round(L, 3)])
                q.put((out_png, img))
                if i % 200 == 0:
                    print(f"render_poses: {i}/{len(cfs)} frames ({(time.time() - t_wall) / max(i, 1) * 1e3:.0f} ms each)",
                          flush=True)
                continue
            R2 = R @ ry(d)
            p2 = p + R @ cam_file.lever - R2 @ cam_file.lever
            t_img, rgb = r.capture(p2, R2, a.settle_s)
            if not checked:
                # the settle check: the same pose again at 0.25 s gives the same picture
                _t, rgb2 = r.capture(p2, R2, 0.25)
                diff = float(np.abs(rgb.astype(int) - rgb2.astype(int)).mean())
                if diff > 0.5:
                    raise SystemExit(f"render_poses: settle {a.settle_s} s gives a different picture than 0.25 s "
                                     f"(mean |diff| {diff:.2f}): raise --settle-s")
                checked = True
                print(f"render_poses: settle check: mean |diff| {diff:.3f} at {a.settle_s} vs 0.25 s", flush=True)
            img = cv2.remap(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), mx, my, cv2.INTER_LINEAR)
            q.put((out_png, img))
            if i % 200 == 0:
                print(f"render_poses: {i}/{len(cfs)} frames ({(time.time() - t_wall) / max(i, 1) * 1e3:.0f} ms each)",
                      flush=True)
    finally:
        r.close()
        for _ in threads:
            q.put(None)
        for t in threads:
            t.join()
    if errors:
        raise SystemExit(f"render_poses: {len(errors)} pictures not written")
    with open(os.path.join(a.out, "poses.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["camera_frame", "t_cap", "pn", "pe", "pd", "qw", "qx", "qy", "qz", "armed"])
        w.writerows(rows)
    gt_corners.write_parquet(label_rows, os.path.join(a.out, f"labels_{scen}.parquet"))
    if st_rows:
        with open(os.path.join(a.out, "stage.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["camera_frame", "n_sub", "exposure_travel_px", "holes", "unrecorded"])
            w.writerows(st_rows)
    if sub_rows:
        with open(os.path.join(a.out, "exposure.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["camera_frame", "n_subposes", "L_max_px"])
            w.writerows(sub_rows)
        ns = np.array([r_[1] for r_ in sub_rows])
        print(f"render_poses: t_exp {a.t_exp_ms:g} ms, sub-poses per frame median {np.median(ns):.0f}, max {ns.max()}; "
              f"sensor {a.sensor or 'off'}")
    print(f"render_poses: {len(rows)} frames, {n_lab} gate labels -> {a.out}; tilt {poses.tilt_deg:+.2f} deg "
          f"(the world's {math.degrees(cam_file.tilt):+.2f} + {math.degrees(d):+.2f} in the pose)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
