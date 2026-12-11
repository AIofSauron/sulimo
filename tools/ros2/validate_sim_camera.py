#!/usr/bin/env python3
"""Validate the simulated camera against Gazebo's own pictures, through the relay that flies
(image_source_node with the distort map): two checks, each a world of its own built on
gazebo_world.py's (the drone and its camera exactly as the course world has them).

    python3 -s tools/ros2/validate_sim_camera.py dots    --out /tmp/simcam_dots
    python3 -s tools/ros2/validate_sim_camera.py charuco --out /tmp/simcam_charuco

dots      a wall of 187 small emissive white spheres (radius 12 mm) 6.0-7.0 m ahead, on black;
          the drone put at 12 poses along a short synthetic path (rolled, pitched, yawed, the
          dots reaching the picture's corners). Each recorded picture's dots are found by
          threshold and intensity-weighted centroid and set against gt_corners' projection of the
          spheres' centres from the same pose (sim_camera.Camera: K, distortion, tilt, lever arm).
          Reported: the RMS, the largest, the mean offset, matched / expected. Bar: RMS <= 0.5 px.
charuco   the archive's ChArUco board (7 x 5 squares, DICT_5X5_100, here 0.20 m squares, 0.15 m
          markers: the size does not enter the intrinsics) as an emissive texture, seen from 36
          poses that put it in every part of the picture at 2.6-3.4 m and up to 35 deg off its
          normal; the pictures written to DIR/images for the archive's calibrator
          (AIGP-Physical-Qualifier tools/survey/calibrate_camera.py --images-dir, which needs
          OpenCV >= 4.7's aruco API: on this laptop `py -3.14`). Bars: fx within 0.3 %, k1
          within 0.01 of the calibration file.

The pictures come back the way they do in flight: gz sim (server, headless rendering) renders the
undistorted pinhole, ros_gz_image bridges it, image_source_node (source:=topic, restamp:=false,
distort_map:=, record_dir:=) distorts it and writes each picture with its stamps. The drone is put
at each pose with the world's set_pose service (gz_pose.py's frames) and held until a picture
rendered after it has been written; that picture is the pose's.

Needs ROS 2 Humble and the workspace sourced (`source ~/aigp_ros2/install/setup.bash`), Gazebo
Harmonic, a GPU EGL can reach (WSL: Mesa D3D12, --gpu NVIDIA).
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import gazebo_world  # noqa: E402
import sim_camera as sc  # noqa: E402

WORLD = gazebo_world.WORLD
FRAME_RE = re.compile(r"f(\d+)_sim(-?\d+)_t(-?\d+)\.png$")
DOT_R = 0.012
STAGE = False      # --stage: the camera stage's wider render (gazebo_world.py --stage), its map


# ---- the worlds ---------------------------------------------------------------------------

def _strip(text, scene):
    """gazebo_world.make's world without the gates and the floor, with this check's scene."""
    text = re.sub(r'    <model name="gate_\d+">.*?\n    </model>\n', "", text, flags=re.S)
    text = re.sub(r'    <model name="floor">.*?</model>\n', "", text, flags=re.S)
    text = re.sub(r"<scene>.*?</scene>", scene, text, flags=re.S)
    return text


def dot_points():
    """The wall: 17 x 11 spheres, 0.625 m x 0.52 m apart, at N 6.0 / 6.5 / 7.0 m in a stagger,
    centred on the drone's start height (1.5 m up)."""
    pts = []
    for i, e in enumerate(np.linspace(-5.0, 5.0, 17)):
        for j, d in enumerate(np.linspace(-1.5 - 2.6, -1.5 + 2.6, 11)):
            pts.append((6.0 + 0.5 * ((i + j) % 3), e, d))
    return np.array(pts)


def dots_world(bundle):
    text = _strip(gazebo_world.make(bundle, stage=STAGE), "<scene><ambient>0 0 0 1</ambient><background>0 0 0 1</background>"
                                             "<grid>false</grid><shadows>false</shadows></scene>")
    vis = []
    for k, (n, e, d) in enumerate(dot_points()):
        vis.append(f'        <visual name="d{k}"><pose>{n:.4f} {-e:.4f} {-d:.4f} 0 0 0</pose><geometry><sphere><radius>{DOT_R}</radius>'
                   "</sphere></geometry><material><ambient>0 0 0 1</ambient><diffuse>0 0 0 1</diffuse><specular>0 0 0 1</specular>"
                   "<emissive>1 1 1 1</emissive></material></visual>")
    model = ['    <model name="dots"><static>true</static><link name="l">', *vis, "      </link></model>"]
    k = text.rindex("  </world>")
    return text[:k] + "\n".join(model) + "\n" + text[k:]


BOARD = dict(squares_x=7, squares_y=5, square=0.20, marker=0.15, dict="DICT_5X5_100", px_per_m=1000, margin_px=100)
BOARD_CENTRE = np.array([3.0, 0.0, -1.5])     # NED; its face looks south, at the drone's start


def board_size_m():
    b = BOARD
    return (b["squares_x"] * b["square"] + 2 * b["margin_px"] / b["px_per_m"],
            b["squares_y"] * b["square"] + 2 * b["margin_px"] / b["px_per_m"])


def charuco_world(bundle, texture):
    text = _strip(gazebo_world.make(bundle, stage=STAGE), "<scene><ambient>1 1 1 1</ambient><background>0.5 0.5 0.5 1</background>"
                                             "<grid>false</grid><shadows>false</shadows></scene>")
    w, h = board_size_m()
    n, e, d = BOARD_CENTRE
    # a plane facing Gazebo's -x (south: toward the drone): the plane's normal +z turned to -x
    model = [f'    <model name="board"><static>true</static><pose>{n} {-e} {-d} 0 {-math.pi / 2} 0</pose><link name="l">',
             f'        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>{h} {w}</size></plane></geometry>',
             "          <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse><specular>0 0 0 1</specular><emissive>1 1 1 1</emissive>",
             f"            <pbr><metal><albedo_map>{texture}</albedo_map><emissive_map>{texture}</emissive_map>"
             "<roughness>1</roughness><metalness>0</metalness></metal></pbr></material>",
             "        </visual>", "      </link></model>"]
    k = text.rindex("  </world>")
    return text[:k] + "\n".join(model) + "\n" + text[k:]


def render_of(cam):
    if STAGE:
        import camera_stage
        return cam.render_pinhole(margin_deg=camera_stage.STAGE_MARGIN_DEG)
    return cam.render_pinhole()


# ---- the poses ----------------------------------------------------------------------------

def dot_poses():
    """12 poses along a short path: (p NED, roll, pitch, yaw), the drone 1.5 m up."""
    out = []
    for k in range(12):
        s = k / 11.0
        p = np.array([0.8 * s, 0.3 * math.sin(2 * math.pi * s), -1.5 + 0.2 * math.cos(2 * math.pi * s)])
        out.append((p, math.radians(10 * math.sin(2 * math.pi * s + 0.4)), math.radians(6 * math.cos(2 * math.pi * s)),
                    math.radians(8 * math.sin(4 * math.pi * s))))
    return out


def look_frame(fwd, roll):
    """OpenCV camera axes (columns right, down, forward) looking along fwd (NED), level, then
    rolled about the optical axis."""
    f = np.asarray(fwd, float) / np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 0.0, 1.0]), f)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    c, s = math.cos(roll), math.sin(roll)
    return np.column_stack([c * right + s * down, -s * right + c * down, f])


def rot_between(a, b):
    """The smallest rotation taking unit a to unit b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def charuco_poses(cam):
    """36 drone poses (p, R_wb): the board's centre at nine places in the picture (columns 380 /
    960 / 1540, rows 270 / 540 / 810 of 1920 x 1080), each from four viewpoints (2.6-3.4 m, up to
    35 deg off the board's normal, rolled -20..+20 deg)."""
    out = []
    targets = [(u, v) for v in (270, 540, 810) for u in (380, 960, 1540)]
    views = [(2.6, 0.0, 0.0, 0.0), (3.0, 30.0, 10.0, 15.0), (3.4, -35.0, -12.0, -20.0), (2.8, 15.0, -20.0, 8.0)]
    fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
    for (u, v) in targets:
        xy = cam.undistort_norm(np.array([(u - cx) / fx, (v - cy) / fy]))
        d_c = np.array([xy[0], xy[1], 1.0])
        for (r, az, el, roll) in views:
            az_r, el_r = math.radians(az), math.radians(el)
            # the camera on a sphere round the board, on its south side (the board's normal is -N)
            off = np.array([-math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), -math.sin(el_r)]) * r
            c = BOARD_CENTRE + off
            f0 = BOARD_CENTRE - c
            R_look = look_frame(f0, math.radians(roll))
            Q = rot_between(np.array([0.0, 0.0, 1.0]), d_c)
            R_world_cv = R_look @ Q.T
            R_wb = R_world_cv @ cam.R_body_cv.T
            out.append((c - R_wb @ cam.lever, R_wb))
    return out


# ---- Gazebo and the relay -----------------------------------------------------------------

class Rig:
    """gz sim + the image bridge + image_source_node recording into `frames`."""

    def __init__(self, world_sdf, bundle_path, dmap, frames, gpu, log_dir):
        self.frames = frames
        os.makedirs(frames, exist_ok=True)
        import gz_child
        self.logs = [open(os.path.join(log_dir, n), "w") for n in ("gz.log", "bridge.log", "relay.log")]
        self.procs = [
            gz_child.popen(["gz", "sim", "-s", "-r", "--headless-rendering", world_sdf], gpu=gpu, stdout=self.logs[0],
                           stderr=subprocess.STDOUT, start_new_session=True),
            subprocess.Popen(["ros2", "run", "ros_gz_image", "image_bridge", "/sim/camera/image_raw"], stdout=self.logs[1],
                             stderr=subprocess.STDOUT, start_new_session=True),
            subprocess.Popen(["ros2", "run", "aigp_nodes", "image_source_node", "--ros-args", "-p", f"bundle:={bundle_path}",
                              "-p", "source:=topic", "-p", "restamp:=false", "-p", f"distort_map:={dmap}",
                              "-p", f"record_dir:={frames}"], stdout=self.logs[2], stderr=subprocess.STDOUT,
                             start_new_session=True)]
        from gz.transport13 import Node as GzNode
        from gz.msgs10.clock_pb2 import Clock
        self.gz = GzNode()
        self.sim_t = None

        def on_clock(msg):
            self.sim_t = msg.sim.sec + msg.sim.nsec * 1e-9
        self.gz.subscribe(Clock, "/clock", on_clock)

    def files(self):
        out = []
        for p in glob.glob(os.path.join(self.frames, "f*.png")):
            m = FRAME_RE.search(os.path.basename(p))
            if m:
                out.append((int(m.group(2)) * 1e-9, p))
        return sorted(out)

    def wait(self, cond, what, timeout=120.0):
        t0 = time.time()
        while not cond():
            for p in self.procs:
                if p.poll() is not None:
                    raise RuntimeError(f"validate_sim_camera: a process ended ({p.args[:3]}, exit {p.returncode}) waiting for {what}")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"validate_sim_camera: no {what} after {timeout:.0f} s")
            time.sleep(0.05)

    def put(self, p, R_wb):
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_pb2 import Pose
        q = sc.rot_to_quat(R_wb)
        req = Pose()
        req.name = "drone"
        req.position.x, req.position.y, req.position.z = p[0], -p[1], -p[2]
        req.orientation.w, req.orientation.x, req.orientation.y, req.orientation.z = q[0], q[1], -q[2], -q[3]
        ok, rep = self.gz.request(f"/world/{WORLD}/set_pose", req, Pose, Boolean, 2000)
        return bool(ok and rep.data)

    def capture(self, p, R_wb, settle_s=0.25):
        """Put the drone at (p, R_wb), hold it, return the first picture rendered settle_s of sim
        time after the pose was acknowledged (and delete the pictures before it)."""
        self.wait(lambda: self.put(p, R_wb), "set_pose acknowledgement")
        self.wait(lambda: self.sim_t is not None, "Gazebo's clock")
        t_set = self.sim_t
        found = []

        def ready():
            fs = self.files()
            later = [f for f in fs if f[0] >= t_set + settle_s]
            if later:
                found.append(later[0])
                for t, path in fs:
                    if t < later[0][0]:
                        os.remove(path)
                return True
            return False
        self.wait(ready, "a picture after the pose")
        time.sleep(0.05)                    # the PNG fully written
        return found[0]

    def close(self):
        for p in reversed(self.procs):
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        for p in reversed(self.procs):
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        for f in self.logs:
            f.close()


def make_bundle(path):
    runs = tempfile.mkdtemp(prefix="simcam_runs_")
    subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", path, "--", "--drone", "gollum", "--fake",
                    "--profile", "gazebo", "--runs-dir", runs], check=True, cwd=REPO)
    return path


# ---- the measurements ---------------------------------------------------------------------

def find_dots(img, thresh=40, min_area=3):
    """(N, 2) intensity-weighted centroids of the bright blobs (background-free picture)."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((g > thresh).astype(np.uint8), 8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < min_area:
            continue
        x0, y0, x1, y1 = max(x - 2, 0), max(y - 2, 0), min(x + w + 2, g.shape[1]), min(y + h + 2, g.shape[0])
        win = g[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        out.append(((win * xx).sum() / win.sum(), (win * yy).sum() / win.sum()))
    return np.array(out).reshape(-1, 2)


def run_dots(a, bundle, bundle_path, cam, work):
    world = os.path.join(work, "dots.sdf")
    with open(world, "w", newline="\n") as f:
        f.write(dots_world(bundle))
    dmap = os.path.join(work, "distort.bin")
    cam.write_distort_map(dmap, render_of(cam))
    rig = Rig(world, bundle_path, dmap, os.path.join(work, "frames"), a.gpu, work)
    import cv2
    pts = dot_points()
    rows, errs = [], []
    try:
        rig.wait(lambda: rig.files(), "the first picture")
        for k, (p, roll, pitch, yaw) in enumerate(dot_poses()):
            R = sc.quat_to_rot(sc.euler_to_quat(roll, pitch, yaw))
            t, path = rig.capture(p, R)
            keep = os.path.join(a.out, f"dots_{k:02d}.png")
            shutil.copy(path, keep)
            img = cv2.imread(keep)
            uv, ok, _ = cam.project(pts, p, R)
            inside = ok & (uv[:, 0] > 6) & (uv[:, 0] < cam.width - 7) & (uv[:, 1] > 6) & (uv[:, 1] < cam.height - 7)
            found = find_dots(img)
            matched = 0
            for q in uv[inside]:
                d = np.linalg.norm(found - q, axis=1) if len(found) else np.array([np.inf])
                j = int(np.argmin(d))
                if d[j] < 3.0:
                    errs.append(found[j] - q)
                    matched += 1
            rows.append((k, int(inside.sum()), matched, len(found)))
            print(f"pose {k:2d}: {matched} of {int(inside.sum())} dots matched ({len(found)} blobs), picture at sim {t:.3f} s")
    finally:
        rig.close()
    e = np.array(errs)
    r = np.linalg.norm(e, axis=1)
    res = dict(poses=len(rows), matched=int(sum(x[2] for x in rows)), expected=int(sum(x[1] for x in rows)),
               rms_px=float(np.sqrt(np.mean(r ** 2))), max_px=float(r.max()), mean_du=float(e[:, 0].mean()),
               mean_dv=float(e[:, 1].mean()), render=list(render_of(cam)[:2]), stage=STAGE)
    print(json.dumps(res, indent=1))
    with open(os.path.join(a.out, "dots_result.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0 if res["rms_px"] <= 0.5 and res["matched"] >= 0.95 * res["expected"] else 1


def run_charuco(a, bundle, bundle_path, cam, work):
    tex = os.path.abspath(a.texture)
    if not os.path.exists(tex):
        raise SystemExit(f"validate_sim_camera: no board texture at {tex} (make it with --make-texture under OpenCV >= 4.7)")
    world = os.path.join(work, "charuco.sdf")
    with open(world, "w", newline="\n") as f:
        f.write(charuco_world(bundle, tex))
    dmap = os.path.join(work, "distort.bin")
    cam.write_distort_map(dmap, render_of(cam))
    imgs = os.path.join(a.out, "images")
    os.makedirs(imgs, exist_ok=True)
    rig = Rig(world, bundle_path, dmap, os.path.join(work, "frames"), a.gpu, work)
    try:
        rig.wait(lambda: rig.files(), "the first picture")
        for k, (p, R) in enumerate(charuco_poses(cam)):
            t, path = rig.capture(p, R)
            shutil.copy(path, os.path.join(imgs, f"view_{k:02d}.png"))
            print(f"view {k:2d}: picture at sim {t:.3f} s")
    finally:
        rig.close()
    print(f"validate_sim_camera: {imgs}: now the archive's calibrator on them (--squares-x {BOARD['squares_x']} --squares-y "
          f"{BOARD['squares_y']} --square-length {BOARD['square']} --marker-length {BOARD['marker']} --dict {BOARD['dict']})")
    return 0


def make_texture(path):
    """The board as a PNG, by OpenCV >= 4.7's aruco API (the calibrator's)."""
    import cv2
    b = BOARD
    board = cv2.aruco.CharucoBoard((b["squares_x"], b["squares_y"]), b["square"], b["marker"],
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, b["dict"])))
    W = b["squares_x"] * int(b["square"] * b["px_per_m"]) + 2 * b["margin_px"]
    H = b["squares_y"] * int(b["square"] * b["px_per_m"]) + 2 * b["margin_px"]
    img = board.generateImage((W, H), marginSize=b["margin_px"])
    # Gazebo's plane lays the texture's width along its local x, which charuco_world's pose turns
    # vertical: the board goes on a quarter turn round so its 7 squares lie across (a turn, never
    # a mirror: a mirrored marker does not decode)
    img = np.ascontiguousarray(np.rot90(img, 1))
    cv2.imwrite(path, img)
    print(f"validate_sim_camera: {path} ({W} x {H})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=("dots", "charuco", "texture"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--bundle", default=None, help="a bundle of the Gazebo profile (default: made in --out)")
    ap.add_argument("--texture", default=None, help="charuco: the board PNG (texture: where to write it)")
    ap.add_argument("--gpu", default="NVIDIA")
    ap.add_argument("--stage", action="store_true",
                    help="the camera stage's wider render (2656 x 1562 for Gollum) and its map: what stage:=true flies with no motion")
    a = ap.parse_args(argv)
    global STAGE
    STAGE = a.stage
    os.makedirs(a.out, exist_ok=True)
    if a.check == "texture":
        make_texture(a.texture or os.path.join(a.out, "charuco_board.png"))
        return 0
    a.texture = a.texture or os.path.join(a.out, "charuco_board.png")
    bundle_path = a.bundle or make_bundle(os.path.join(a.out, "bundle.json"))
    with open(bundle_path, encoding="utf-8") as f:
        bundle = json.load(f)
    cam = sc.Camera.from_bundle(bundle)
    work = tempfile.mkdtemp(prefix=f"simcam_{a.check}_")
    print(f"validate_sim_camera: {a.check}, camera {cam.width} x {cam.height} fx {cam.K[0, 0]:.3f}, render "
          f"{render_of(cam)[:2]}, work {work}")
    return (run_dots if a.check == "dots" else run_charuco)(a, bundle, bundle_path, cam, work)


if __name__ == "__main__":
    sys.exit(main())
