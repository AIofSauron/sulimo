"""The model's flight in Gazebo: the course world the stack flies in, with the flight played into it
and recorded.

    python3 -s tools/quad/fly.py gazebo /tmp/quad8/flight.npz             # headless, recorded
    python3 -s tools/quad/fly.py gazebo /tmp/quad8/flight.npz --gui       # Gazebo's window too (WSLg)

The world is tools/ros2/gazebo_world.py's, from a bundle of the Gazebo profile (made here once with
tools/ros2/bundle.py, kept as bundle.json beside the output): the map's eleven openings as the real
gates, and the `drone` model with the detector's camera. Added for the show, and only here:

    quad8      the airframe drawn to the model's size: arms, motors, the 8-inch prop discs (front
               orange)
    path       the timed spline as dots coloured by the fitted speed (viridis: blue slow, yellow fast)
    chase      a camera trailing the drone 1.8 m back along the flown path, 0.5 m up
    overview   a camera straight above the course, north to the right; the drone and its trail are
               drawn onto its picture (at the course's scale the airframe is a few pixels)

The drone's own camera (FPV) masks out the airframe and the dots, so its picture is the stack's
world as the detector would see it; the show's cameras mask out the stack's drone plate (a
0.25 m black square under its camera), which only the airframe stands for here. The FPV camera
is the flight's (fly.py fit --camera, --cam-tilt; camera.py): its intrinsics scaled to the
bundle's picture width, without distortion, tilted up as the flight's and at its lever arm, so
the picture is the one the summary's camera lines count; --cam-tilt shows another tilt on the
same flight. A flight.npz written before the camera was keeps the bundle's.

As in the stack's simulator, Gazebo only renders: the flight was integrated by model.py under
control.py (fly.py fit), and here each pose is put where flight.npz says, in real time (--speed
scales it), through the world's set_pose_vector service (gz_pose.py's frames: Gazebo is x north,
y west, z up). The pictures come back on Gazebo's transport and are written to gazebo.mp4 as one
frame (the chase camera; the drone's camera; the overview), with the time, the speed and the
tilt; plus stills/*.png every few seconds.

Gazebo waits for its cameras to render before it steps, so a world that renders slowly also
answers set_pose slowly: the summary line says how many poses and pictures a second it managed.
Under WSL every picture is read back through Mesa's D3D12 layer, which is what limits the sizes.
"""
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
WORLD = "aigp_course"
# Visibility (a camera sees a visual when its mask AND the visual's flags is not zero; both default
# to every bit): the show's airframe and dots carry only SHOW, which the drone camera masks out;
# the stack's own drone plate carries only STACK, which the show's cameras mask out.
STACK_FLAG, SHOW_FLAG = 1, 2
FPV_MASK = 0xFFFFFFFF & ~SHOW_FLAG
SHOW_MASK = 0xFFFFFFFF & ~STACK_FLAG


def arguments(g):
    g.add_argument("--bundle", default=None, help="a bundle of the Gazebo profile (default: bundle.json in --out, made "
                                                  "there with tools/ros2/bundle.py the first time)")
    g.add_argument("--out", default=None, help="where gazebo.mp4 and stills/ go (default: beside flight.npz)")
    g.add_argument("--gui", action="store_true", help="open Gazebo's window as well")
    g.add_argument("--gpu", default="NVIDIA", help="WSL: render on the GPU whose name contains this (gazebo.launch.py's gpu:=)")
    g.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time)")
    g.add_argument("--rate", type=float, default=60.0, help="Hz: poses sent to Gazebo")
    g.add_argument("--chase", default="1280x720", help="the chase camera's picture, WxH")
    g.add_argument("--overview", default="640x360", help="the overview camera's picture, WxH, or 'off'")
    g.add_argument("--no-path", action="store_true", help="do not draw the spline")
    g.add_argument("--stills-every", type=float, default=4.0, help="s of flight between stills")
    g.add_argument("--cam-tilt", type=float, default=None, help="deg, up: the drone camera's tilt (default: the flight's)")
    g.add_argument("--look", default="venue", choices=["venue", "plain"],
                   help="the world's dress (gazebo_world.py): venue, the measured gates, light and backdrop (the stack's "
                        "default since 2026-10-10); plain, red boxes")


def _size(text):
    w, h = (int(x) for x in text.lower().split("x"))
    return w, h


# ---- the world --------------------------------------------------------------------------------

def _gz(p):
    """NED -> Gazebo's x north, y west, z up."""
    return float(p[0]), -float(p[1]), -float(p[2])


def _material(rgba):
    r, g, b, a = rgba
    tr = f"<transparency>{1 - a:.2f}</transparency>" if a < 1 else ""
    return f"<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse></material>{tr}"


def _visual(name, xyz, geometry, rgba, rpy=(0, 0, 0), flags=None):
    vf = f"<visibility_flags>{flags}</visibility_flags>" if flags is not None else ""
    return (f'        <visual name="{name}"><pose>{xyz[0]:.4f} {xyz[1]:.4f} {xyz[2]:.4f} {rpy[0]:.4f} {rpy[1]:.4f} {rpy[2]:.4f}</pose>'
            f"<geometry>{geometry}</geometry>{_material(rgba)}{vf}</visual>")


def _camera(name, topic, size, hfov, fps=30):
    """One of the show's cameras: it does not see the stack's drone plate."""
    w, h = size
    return (f'        <sensor name="{name}" type="camera"><update_rate>{fps}</update_rate><always_on>1</always_on>'
            f"<topic>{topic}</topic><camera><horizontal_fov>{hfov:.4f}</horizontal_fov><image><width>{w}</width>"
            f"<height>{h}</height><format>R8G8B8</format></image><clip><near>0.05</near><far>300</far></clip>"
            f"<visibility_mask>{SHOW_MASK}</visibility_mask></camera></sensor>")


def _free_model(name, body, pose="0 0 -5 0 0 0"):
    return [f'    <model name="{name}">', f"      <pose>{pose}</pose>", '      <link name="base">',
            "        <gravity>false</gravity><kinematic>true</kinematic>",
            "        <inertial><mass>0.1</mass><inertia><ixx>0.001</ixx><iyy>0.001</iyy><izz>0.001</izz></inertia></inertial>",
            *body, "      </link>", "    </model>"]


class Overview:
    """A camera straight above the course's middle, north to the picture's right, high enough to see
    every gate; and where a NED point falls in its picture."""

    HFOV = 1.1

    def __init__(self, gate_p, size, margin=4.0):
        gp = np.asarray(gate_p, float)
        self.w, self.h = size
        self.n_c, self.e_c = (gp[:, 0].max() + gp[:, 0].min()) / 2, (gp[:, 1].max() + gp[:, 1].min()) / 2
        half_n = (gp[:, 0].max() - gp[:, 0].min()) / 2 + margin
        half_e = (gp[:, 1].max() - gp[:, 1].min()) / 2 + margin
        t = math.tan(self.HFOV / 2)
        self.height = max(half_n / t, half_e / (t * self.h / self.w))
        self.f = (self.w / 2) / t

    def sdf(self):
        # pitch +90 deg looks down; yaw +90 deg turns the picture's right from east to north
        return [f'    <model name="overview"><static>true</static><pose>{self.n_c:.3f} {-self.e_c:.3f} {self.height:.3f} 0 '
                f'{math.pi / 2:.6f} {math.pi / 2:.6f}</pose>', '      <link name="base">',
                _camera("overview_cam", "/quad8/overview", (self.w, self.h), self.HFOV), "      </link>", "    </model>"]

    def pixel(self, p_ned):
        depth = self.height + p_ned[..., 2]            # NED z is minus the height
        u = self.w / 2 + self.f * (p_ned[..., 0] - self.n_c) / depth
        v = self.h / 2 + self.f * (p_ned[..., 1] - self.e_c) / depth
        return np.stack([u, v], axis=-1)


def extras(F, chase, overview, show_path=True):
    """The show's models, as SDF lines."""
    arm, prop_d = float(F["arm"]), float(F["prop_d"])
    h = arm / math.sqrt(2.0)
    dark, darker = (0.15, 0.15, 0.15, 1), (0.12, 0.12, 0.12, 1)
    box = "<box><size>{:.4f} {:.4f} {:.4f}</size></box>".format
    cyl = "<cylinder><radius>{:.4f}</radius><length>{:.4f}</length></cylinder>".format
    # the airframe in the link's frame (x forward, y left, z up): FR, RR, RL, FL
    body = [_visual("plate", (0, 0, -0.02), box(0.16, 0.10, 0.03), dark, flags=SHOW_FLAG),
            _visual("arm_a", (0, 0, -0.02), box(2 * arm, 0.025, 0.012), darker, (0, 0, math.pi / 4), SHOW_FLAG),
            _visual("arm_b", (0, 0, -0.02), box(2 * arm, 0.025, 0.012), darker, (0, 0, -math.pi / 4), SHOW_FLAG),
            _visual("nose", (0.09, 0, -0.015), box(0.03, 0.06, 0.03), (1.0, 0.5, 0.0, 1), flags=SHOW_FLAG)]
    for i, (x, y) in enumerate([(h, -h), (-h, -h), (-h, h), (h, h)]):
        body.append(_visual(f"motor{i}", (x, y, -0.005), cyl(0.016, 0.03), (0.3, 0.3, 0.3, 1), flags=SHOW_FLAG))
        col = (0.9, 0.35, 0.1, 0.55) if x > 0 else (0.2, 0.2, 0.2, 0.55)     # the front props orange
        body.append(_visual(f"prop{i}", (x, y, 0.014), cyl(prop_d / 2.0, 0.004), col, flags=SHOW_FLAG))
    s = _free_model("quad8", body)
    s += _free_model("chase", [_camera("chase_cam", "/quad8/chase", chase, 1.15)])
    if overview is not None:
        s += overview.sdf()
    if show_path:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import cm
        pts, spd = np.asarray(F["path_pts"], float), np.asarray(F["path_speed"], float)
        vmax = float(np.max(spd))
        keep = [0]
        for k in range(1, len(pts)):                                          # a dot every 0.5 m
            if np.linalg.norm(pts[k] - pts[keep[-1]]) >= 0.5:
                keep.append(k)
        vis = []
        for n, k in enumerate(keep):
            r, g, b, _ = cm.viridis(min(max(spd[k] / max(vmax, 1e-6), 0.0), 1.0))
            x, y, z = _gz(pts[k])
            vis.append(f'        <visual name="d{n}"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose><geometry><sphere><radius>0.025</radius>'
                       f"</sphere></geometry><material><ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient><diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>"
                       f"<emissive>{0.6 * r:.3f} {0.6 * g:.3f} {0.6 * b:.3f} 1</emissive></material>"
                       f"<visibility_flags>{SHOW_FLAG}</visibility_flags></visual>")
        s += ['    <model name="path"><static>true</static><link name="dots">', *vis, "      </link>", "    </model>"]
    return s


def fpv_camera(bundle, F, tilt_deg=None):
    """The bundle with its camera made the flight's: the intrinsics scaled to the bundle's picture
    width, no distortion (camera.py's pinhole), the lever arm, and the tilt (tilt_deg, else the
    flight's). A flight without a camera keeps the bundle's, but for tilt_deg. Returns
    (the bundle, the tilt in degrees)."""
    import copy
    b = copy.deepcopy(bundle)
    host = b["est"]["host"]
    tilt = math.degrees(float(host["camera_tilt_rad"]))
    if "cam_K" not in F and tilt_deg is None:
        return b, tilt
    if "cam_K" in F:
        v = b["vision"]
        fx, fy, cx, cy = (float(x) for x in F["cam_K"])
        w, h = (int(x) for x in F["cam_size"])
        k = int(v.get("tap_width") or v["camera"]["width"]) / w
        v["camera"]["width"], v["camera"]["height"] = w, h
        v["detector"]["detect"]["K"] = [[fx * k, 0.0, cx * k], [0.0, fy * k, cy * k], [0.0, 0.0, 1.0]]
        v["detector"]["detect"]["dist"] = [0.0] * 5
        b["est"]["cam_offset"] = [float(x) for x in F["cam_offset"]]
        tilt = float(F["cam_tilt_deg"])
    if tilt_deg is not None:
        tilt = float(tilt_deg)
    host["camera_tilt_rad"] = math.radians(tilt)
    return b, tilt


def make_world(bundle_path, F, chase, overview, show_path, cam_tilt=None, look="venue"):
    """gazebo_world.make's world for the bundle with the show's models added; the drone camera
    the flight's (fpv_camera), masked against them, the drone's plate flagged so the show's
    cameras leave it out. What the drone camera sees is otherwise the stack's world unchanged.
    Returns (the world's SDF text, the drone camera's tilt in degrees)."""
    sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))
    import json
    import gazebo_world
    with open(bundle_path, encoding="utf-8") as fh:
        bundle, tilt = fpv_camera(json.load(fh), F, cam_tilt)
    text = gazebo_world.make(bundle, look=look)
    k = text.index('<sensor name="camera" type="camera">')
    k = text.index("<camera>", k) + len("<camera>")
    text = text[:k] + f"<visibility_mask>{FPV_MASK}</visibility_mask>" + text[k:]
    k = text.index("</visual>", text.index('<visual name="body">', text.index('<model name="drone">')))
    text = text[:k] + f"<visibility_flags>{STACK_FLAG}</visibility_flags>" + text[k:]
    k = text.rindex("  </world>")
    return text[:k] + "\n".join(extras(F, chase, overview, show_path)) + "\n" + text[k:], tilt


def make_bundle(path):
    runs = tempfile.mkdtemp(prefix="quad8_runs_")
    subprocess.run([sys.executable, "-s", os.path.join(REPO, "tools", "ros2", "bundle.py"), "--out", path, "--",
                    "--drone", "gollum", "--fake", "--profile", "gazebo", "--runs-dir", runs], check=True, cwd=REPO)
    return path


def fix_drawer(F, tilt_deg, X, state, show_s=0.1):
    """The detector's sightings drawn where it put them in the drone camera's picture: each one captured in the last
    show_s s. A PnP fix with a normal as the 1.5 m opening it measured (its centre, its normal, upright by the gravity in
    the body), a bearing as a ring on its ray. Green / orange: the fusion accepted it; grey: it did not. The camera is
    the flight's (cam_K, cam_offset, the tilt up), the pinhole the FPV picture is rendered with."""
    import cv2
    fx, fy, cx, cy = (float(v) for v in F["cam_K"])
    w0 = float(F["cam_size"][0])
    off = np.asarray(F["cam_offset"], float)
    tl = math.radians(tilt_deg)
    fwd, down = np.array([math.cos(tl), 0.0, -math.sin(tl)]), np.array([math.sin(tl), 0.0, math.cos(tl)])
    fix, meth = np.asarray(F["fix"], float), [str(m).replace("hsv+", "").replace("v2+", "") for m in F["fix_method"]]
    half = 0.749

    def body_up(q):                                   # NED up (0, 0, -1) in the body frame: R^T e_up
        w, x, y, z = q
        return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])

    def draw(img):
        s = img.shape[1] / w0
        px = lambda p: None if (p - off) @ fwd < 0.05 else (                           # noqa: E731
            (cx + fx * (p - off)[1] / ((p - off) @ fwd)) * s, (cy + fy * ((p - off) @ down) / ((p - off) @ fwd)) * s)
        t, k = state["t"], state["k"]
        up = body_up(X[k, 6:10])
        for j in np.nonzero((fix[:, 0] > t - show_s) & (fix[:, 0] <= t))[0]:
            _, acc, bearing, r, az, el, nx, ny, nz = fix[j]
            pb = r * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            n = np.array([nx, ny, nz])
            if not bearing and np.linalg.norm(n) > 0.5:
                right = np.cross(up, n); right /= max(np.linalg.norm(right), 1e-9)
                upv = np.cross(n, right); upv /= max(np.linalg.norm(upv), 1e-9)
                pts = [px(pb + a * half * right + b * half * upv) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                if any(p is None for p in pts):
                    continue
                col = (60, 220, 60) if acc else (170, 170, 170)
                cv2.polylines(img, [np.round(np.array(pts)).astype(np.int32)], True, col, 2, cv2.LINE_AA)
                anchor = pts[3]
            else:
                p = px(pb)
                if p is None:
                    continue
                col = (0, 140, 255) if acc else (170, 170, 170)
                cv2.circle(img, (int(round(p[0])), int(round(p[1]))), 9, col, 2, cv2.LINE_AA)
                anchor = (p[0] + 11, p[1])
            cv2.putText(img, meth[j], (int(anchor[0]), int(anchor[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    return draw


# ---- the playback -----------------------------------------------------------------------------

def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def look_at(cam, target):
    """Gazebo quaternion (w, x, y, z) of a camera at `cam` looking at `target` (Gazebo coordinates)."""
    d = np.asarray(target) - np.asarray(cam)
    yaw = math.atan2(d[1], d[0])
    pitch = -math.atan2(d[2], math.hypot(d[0], d[1]))
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qy = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
    return quat_mul(qz, qy)


class Recorder:
    """The cameras' latest pictures, composed 30 times a second of wall-clock time into one video
    frame: the chase picture at 1280 x 720 on the left, the drone's camera and the overview at
    640 x 360 on the right, the overview with the drone and its trail drawn on. On the wall clock,
    not on each picture's arrival, so the video runs in real time whatever Gazebo's real-time
    factor (a picture that has not changed is written again)."""

    FPS = 30.0

    def __init__(self, out_mp4, overlay, overview, trail, big_fpv=False):
        import cv2
        self.cv2 = cv2
        # big_fpv (a flight with the detector's fixes): 1920 x 1080, the chase and the drone camera side by side on top
        # at 960 x 540, the overview and the readouts below, so the fixes drawn in the drone camera can be read
        self.big = big_fpv
        self.size = (1920, 1080) if big_fpv else (1920, 720)
        self.lock = threading.Lock()
        self.latest = {}
        self.n = {}
        self.overlay = overlay                   # () -> (text lines, the drone's index, the nose's gate or None)
        self.overview, self.trail = overview, trail
        self.frames = 0
        self.writer = None
        for fourcc in ("avc1", "mp4v"):          # H.264 where OpenCV's FFmpeg has it: a browser plays it
            w = cv2.VideoWriter(out_mp4, cv2.VideoWriter_fourcc(*fourcc), self.FPS, self.size)
            if w.isOpened():
                self.writer, self.fourcc = w, fourcc
                break
        if self.writer is None:
            raise RuntimeError(f"cannot write {out_mp4}")
        self.last = None
        self._stop = threading.Event()
        self._thread = None
        self.draw_fpv = None                     # (picture) -> None: draws the detector's sightings on it (run())
        self.est = None                          # the estimate's positions, drawn on the overview beside the truth

    def cb(self, name):
        def on_image(msg):
            img = np.frombuffer(msg.data, np.uint8)
            if img.size != msg.height * msg.width * 3:
                return
            img = img.reshape(msg.height, msg.width, 3)[:, :, ::-1]          # RGB -> BGR
            with self.lock:
                self.latest[name] = img
                self.n[name] = self.n.get(name, 0) + 1
        return on_image

    def start(self):
        def loop():
            t_next = time.time()
            while not self._stop.is_set():
                self._compose()
                t_next += 1.0 / self.FPS
                time.sleep(max(0.0, t_next - time.time()))
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def _overview_picture(self, latest, k, target):
        cv2 = self.cv2
        ov = latest["overview"].copy()
        px = self.overview.pixel(self.trail[:k + 1:5])
        cv2.polylines(ov, [np.round(px).astype(np.int32)], False, (40, 40, 255), 2, cv2.LINE_AA)
        if target is not None:                       # the gate the nose is on: a yellow ring
            gu, gv = (int(round(c)) for c in self.overview.pixel(np.asarray(target, float)))
            cv2.circle(ov, (gu, gv), 22, (0, 220, 255), 3, cv2.LINE_AA)
        u, v = (int(round(c)) for c in self.overview.pixel(self.trail[k]))
        cv2.circle(ov, (u, v), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(ov, (u, v), 7, (0, 0, 0), 2, cv2.LINE_AA)
        if self.est is not None:                     # where the drone thought it was: an orange dot, on top
            eu, ev = (int(round(c)) for c in self.overview.pixel(self.est[k]))
            cv2.line(ov, (u, v), (eu, ev), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(ov, (eu, ev), 6, (0, 140, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, (eu, ev), 6, (0, 0, 0), 1, cv2.LINE_AA)
        return ov

    def _text(self, frame, text, xy, scale, thick=1):
        cv2 = self.cv2
        cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(frame, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)

    def _compose_big(self, latest, lines, k, target):
        cv2 = self.cv2
        frame = np.full((1080, 1920, 3), 24, np.uint8)
        if "chase" in latest:
            frame[:540, :960] = cv2.resize(latest["chase"], (960, 540))
        if "fpv" in latest:
            fpv = latest["fpv"].copy()
            self.draw_fpv(fpv)
            frame[:540, 960:] = cv2.resize(fpv, (960, 540))
        if "overview" in latest:
            frame[540:, :960] = cv2.resize(self._overview_picture(latest, k, target), (960, 540))
        for x, y, label in ((10, 28, "chase camera"), (970, 28, "drone camera: the detector's fixes where it put them"),
                            (10, 568, "overview, north to the right: white the true position, orange the estimate")):
            self._text(frame, label, (x, y), 0.65)
        for i, text in enumerate(lines):                       # the readouts, in their own panel
            self._text(frame, text, (990, 610 + 40 * i), 0.68, 2)
        legend = [((60, 220, 60), "box", "PnP fix, accepted: the opening the detector measured"),
                  ((0, 140, 255), "ring", "bearing only, accepted"),
                  ((170, 170, 170), "box", "rejected by the estimator (stale, ambiguous, failed its check)")]
        for i, (col, shape, text) in enumerate(legend):
            y = 820 + 40 * i
            if shape == "box":
                cv2.rectangle(frame, (990, y - 18), (1014, y + 4), col, 2, cv2.LINE_AA)
            else:
                cv2.circle(frame, (1002, y - 7), 11, col, 2, cv2.LINE_AA)
            self._text(frame, text, (1030, y), 0.65)
        return frame

    def _compose(self):
        cv2 = self.cv2
        lines, k, target = self.overlay()
        with self.lock:
            latest = dict(self.latest)
        if self.big:
            frame = self._compose_big(latest, lines, k, target)
            self.writer.write(frame)
            self.frames += 1
            self.last = frame
            return
        frame = np.zeros((720, 1920, 3), np.uint8)
        if "chase" in latest:
            frame[:, :1280] = cv2.resize(latest["chase"], (1280, 720))
        if "fpv" in latest:
            fpv = latest["fpv"]
            if self.draw_fpv is not None:
                fpv = fpv.copy()
                self.draw_fpv(fpv)
            frame[:360, 1280:] = cv2.resize(fpv, (640, 360))
        if "overview" in latest:
            ov = latest["overview"].copy()
            px = self.overview.pixel(self.trail[:k + 1:5])
            cv2.polylines(ov, [np.round(px).astype(np.int32)], False, (40, 40, 255), 2, cv2.LINE_AA)
            if target is not None:                       # the gate the nose is on: a yellow ring
                gu, gv = (int(round(c)) for c in self.overview.pixel(np.asarray(target, float)))
                cv2.circle(ov, (gu, gv), 22, (0, 220, 255), 3, cv2.LINE_AA)
            u, v = (int(round(c)) for c in self.overview.pixel(self.trail[k]))
            if self.est is not None:                     # where the drone thought it was: an orange dot
                eu, ev = (int(round(c)) for c in self.overview.pixel(self.est[k]))
                cv2.line(ov, (u, v), (eu, ev), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.circle(ov, (eu, ev), 6, (0, 140, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, (u, v), 7, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, (u, v), 7, (0, 0, 0), 2, cv2.LINE_AA)
            frame[360:, 1280:] = cv2.resize(ov, (640, 360))
        for y, text in enumerate(lines):
            cv2.putText(frame, text, (20, 40 + 34 * y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(frame, text, (20, 40 + 34 * y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
        labels = [(25, "drone camera"), (385, "overview (north to the right)")]
        if self.draw_fpv is not None:
            labels = [(25, "drone camera: detector fixes, green PnP / orange bearing accepted, grey rejected"),
                      (385, "overview (north to the right): white true, orange estimate")]
        for y, label in labels:
            cv2.putText(frame, label, (1290, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, (1290, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(frame)
        self.frames += 1
        self.last = frame

    def still(self, path):
        last = self.last
        if last is not None:
            self.cv2.imwrite(path, last)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5.0)
        self.writer.release()


def run(a):
    F = dict(np.load(a.flight, allow_pickle=False))
    out = a.out or os.path.dirname(os.path.abspath(a.flight))
    stills = os.path.join(out, "stills")
    os.makedirs(stills, exist_ok=True)
    for name in os.listdir(stills):                             # this run's stills only
        if name.endswith(".png"):
            os.remove(os.path.join(stills, name))
    bundle = a.bundle or os.path.join(out, "bundle.json")
    if not os.path.exists(bundle):
        make_bundle(bundle)
    chase = _size(a.chase)
    overview = None if a.overview.lower() == "off" else Overview(F["gate_p"], _size(a.overview))
    world = os.path.join(out, "quad8_course.sdf")
    sdf, cam_tilt = make_world(bundle, F, chase, overview, not a.no_path, a.cam_tilt, a.look)
    with open(world, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(sdf)
    cam_name = str(F["cam_name"]) if "cam_name" in F else "the bundle's"
    print(f"gz_show: world {world}; the drone camera {cam_name}, {cam_tilt:.1f} deg up")

    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.pose_pb2 import Pose
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    if os.path.join(REPO, "tools", "ros2") not in sys.path:
        sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))
    import gz_child                  # Mesa's adapter (gpu) is the one setting the gz child takes from a variable
    cmd = ["gz", "sim", "-r", world] if a.gui else ["gz", "sim", "-s", "-r", "--headless-rendering", world]
    gz = gz_child.popen(cmd, gpu=a.gpu, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    node = Node()
    t, X = F["t"], F["x"]
    # the chase camera's station: 1.8 m back along the flown path
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(X[:, 0:3], axis=0), axis=1))])
    state = dict(t=0.0, k=0)
    # the heading law (fly.py fit --yaw), and the gate the nose is on, sample by sample (handoff only)
    yaw_mode = str(F["yaw_mode"]) if "yaw_mode" in F else "tangent"
    yaw_gate = F["yaw_gate"] if "yaw_gate" in F else None
    gate_pos = {str(lab): p for lab, p in zip(F["gate_label"], F["gate_p"])}

    def overlay():
        k = state["k"]
        q = X[k, 6:10]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (q[1] ** 2 + q[2] ** 2)))))
        title = str(F["title"]) if "title" in F else "generic 8-inch quad (tools/quad/quad8.yaml)"
        lines = [f"{title}   t {state['t']:5.1f} s   camera {cam_tilt:.0f} deg up",
                 f"speed {np.linalg.norm(X[k, 3:6]):4.1f} m/s   tilt {tilt:4.1f} deg   height {-X[k, 2]:4.2f} m"
                 + (f"   tracking error {F['track_err'][k]:4.2f} m" if "track_err" in F and np.isfinite(F["track_err"][k]) else "")]
        target = None
        if yaw_mode == "handoff" and yaw_gate is not None:
            lab = str(yaw_gate[min(k, len(yaw_gate) - 1)])
            lines.append(f"yaw: handoff, the nose on gate {lab}" if lab else "yaw: handoff, past the last gate")
            target = gate_pos.get(lab)
        else:
            lines.append(f"yaw: {yaw_mode}")
        return lines, k, target

    rec = Recorder(os.path.join(out, "gazebo.mp4"), overlay, overview, X[:, 0:3], big_fpv="fix" in F and "cam_K" in F)
    if "fix" in F and "cam_K" in F:
        rec.est = np.asarray(F["est_p"], float) if "est_p" in F else None
        rec.draw_fpv = fix_drawer(F, cam_tilt, X, state)
    cams = [("chase", "/quad8/chase"), ("fpv", "/sim/camera/image_raw")]
    if overview is not None:
        cams.append(("overview", "/quad8/overview"))
    svc, svc_v = f"/world/{WORLD}/set_pose", f"/world/{WORLD}/set_pose_vector"
    use_vector = [False]                                       # probed once the server answers
    # Once this process subscribes to the cameras, a blocking request's reply waits behind the
    # pictures' callbacks for Python's lock, which the waiting request holds: every request then
    # sits out its whole timeout (measured: 1 ms without the subscriptions, the timeout with them),
    # although the server applies the pose at once. So the server's readiness is probed before
    # subscribing, and in flight a pose is sent with a short timeout and its reply not waited for.
    timeout_ms = [300]

    def pose(name, xyz, q):
        m = Pose()
        m.name = name
        m.position.x, m.position.y, m.position.z = xyz
        m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = q
        return m

    def put(k):
        p, q = X[k, 0:3], X[k, 6:10]
        xyz, qg = _gz(p), (q[0], q[1], -q[2], -q[3])
        back = np.interp(arc[k] - 1.8, arc, np.arange(len(arc)))
        kb = int(back)
        pb = X[kb, 0:3] + (back - kb) * (X[min(kb + 1, len(X) - 1), 0:3] - X[kb, 0:3])
        if arc[k] < 1.8:                                       # the start: behind the first heading
            yaw0 = float(F["yaw_ref"][0])
            pb = X[0, 0:3] - (1.8 - arc[k]) * np.array([math.cos(yaw0), math.sin(yaw0), 0.0])
        cam = _gz(pb + np.array([0.0, 0.0, -0.5]))
        poses = [pose("drone", xyz, qg), pose("quad8", xyz, qg), pose("chase", cam, look_at(cam, xyz))]
        if use_vector[0]:
            req = Pose_V()
            req.pose.extend(poses)
            ok, rep = node.request(svc_v, req, Pose_V, Boolean, timeout_ms[0])
            return bool(ok and rep.data)
        oks = [node.request(svc, m, Pose, Boolean, timeout_ms[0]) for m in poses]
        return all(ok and rep.data for ok, rep in oks)

    def wait_until(cond, what):
        while not cond():
            if gz.poll() is not None or time.time() - t_wait > 90:
                raise RuntimeError(f"gz_show: {what} not after {time.time() - t_wait:.0f} s (gz exit {gz.poll()}, "
                                   f"pictures {rec.n})")
            time.sleep(0.2)

    try:
        t_wait = time.time()
        wait_until(lambda: put(0), "the server's set_pose")    # no subscription yet: the replies come
        use_vector[0] = True                                    # one request for the three poses, if the world has it
        if not put(0):
            use_vector[0] = False
        for name, topic in cams:
            node.subscribe(Image, topic, rec.cb(name))
        wait_until(lambda: all(rec.n.get(c, 0) > 3 for c, _ in cams), "every camera's pictures")
        timeout_ms[0] = 5                                       # from here on: sent, not waited for
        print(f"gz_show: Gazebo up in {time.time() - t_wait:.1f} s; set_pose_vector {'yes' if use_vector[0] else 'no'}; "
              f"recording with {rec.fourcc}")
        n_start = dict(rec.n)
        rec.start()
        dt = 1.0 / a.rate
        t0 = time.time() + 1.0                                  # a second at the start, still
        next_still = 0.0
        n_sent, lat = 0, []
        while True:
            now = time.time()
            tf = max(0.0, (now - t0) * a.speed)
            k = min(int(np.searchsorted(t, tf)), len(t) - 1)
            state["t"], state["k"] = tf, k
            t_put = time.time()
            put(k)
            lat.append(time.time() - t_put)
            n_sent += 1
            if tf >= next_still:
                rec.still(os.path.join(out, "stills", f"t{tf:05.1f}.png"))
                next_still += a.stills_every
            if tf > t[-1] + 1.5:
                break
            time.sleep(max(0.0, dt - (time.time() - now)))
        rec.still(os.path.join(out, "stills", "end.png"))
        wall = time.time() - t0
        rates = ", ".join(f"{c} {(rec.n.get(c, 0) - n_start.get(c, 0)) / wall:.1f}" for c, _ in cams)
        print(f"gz_show: {t[-1]:.1f} s of flight played in {wall:.1f} s: {n_sent} poses ({n_sent / wall:.0f} a second, "
              f"set_pose median {1000 * np.median(lat):.0f} ms); pictures a second: {rates}; {rec.frames} video frames "
              f"at {rec.FPS:.0f} a second")
        if a.gui:
            print("gz_show: Gazebo's window stays open; close it to end")
            gz.wait()
    finally:
        rec.close()
        if gz.poll() is None:
            gz.terminate()
            try:
                gz.wait(10)
            except subprocess.TimeoutExpired:
                gz.kill()
    print(f"gz_show: {out}/gazebo.mp4, {out}/stills/")
    return 0
