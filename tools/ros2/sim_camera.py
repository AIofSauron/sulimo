#!/usr/bin/env python3
"""The simulated drone camera: one model for what Gazebo renders, what the relay distorts and
what the ground-truth corners are projected through (tools/ros2/gazebo_world.py,
image_source_node's `distort_map`, tools/ros2/gt_corners.py).

The camera is a drone's calibrated one: OpenCV's pinhole with the five-coefficient radial-
tangential distortion (k1 k2 p1 p2 k3) at the calibration's own size (Gollum: 1920 x 1080), the
mount's tilt and the lever arm from the calibration file.

Gazebo renders an UNDISTORTED pinhole (`render_pinhole`: square pixels, the principal point at the
picture's centre, the real camera's field and 10 % more), and the relay turns that into the
distorted picture with OpenCV's exact model (`distort_map`): for each pixel of the distorted output
the map holds where that pixel's ray lands in the pinhole render, i.e. the undistorted location,
found by Newton's method on cv2.projectPoints' forward model. Gazebo's own `<distortion>` is not
used: its p1/p2 sign and its centre convention are not verified against OpenCV's.

Conventions, written down once (checked against flight_client/camera_model.py,
flight_client/gate_detector.py:_camera_to_body and ros2_ws/src/aigp_nodes/scripts/gz_pose.py):

    world      NED. The drone's pose (p, q): q (w, x, y, z) rotates FRD body vectors into NED
               (aigp_msgs/EstimatorState, tools/quad/model.py).
    tilt       `camera_tilt_deg`, UP-positive (Gollum -2.2: the camera looks 2.2 deg below the
               body's x axis). The optical axis in the body is (cos t, 0, -sin t) FRD;
               gate_detector's camera -> body rotation is exactly the inverse of this one.
    lever arm  `camera_offset_body_m`, FRD, metres, the camera's position from the body origin
               (0.12, 0.02, 0.013: ahead, right, below). The camera's centre in the world is
               p + R(q) lever.
    camera     OpenCV's: x right, y down, z along the optical axis; R_body_cv's columns are those
               axes in FRD: right (0, 1, 0), down (sin t, 0, cos t), forward (cos t, 0, -sin t).
    Gazebo     the camera sensor sits in the drone's FLU link at (ox, -oy, -oz) with roll, pitch,
               yaw (0, -t, 0): a positive turn about FLU's y (left) tips +x DOWN, so -t with t
               up-positive is right; its picture's right is the sensor's -y, its down -z.
    pixels     OpenCV's: integer coordinates at pixel CENTRES, the picture spanning -0.5 .. W-0.5.
               A pinhole render of W x H with a horizontal field h therefore has
               fx = fy = (W / 2) / tan(h / 2) and its centre at ((W - 1) / 2, (H - 1) / 2).
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
MAP_MAGIC = b"AIGPDMAP"          # the distort map file: magic, 4 x int32 (out_w, out_h, render_w, render_h),
                                 # then map_x and map_y, out_h x out_w float32 each, row-major


def quat_to_rot(q):
    """(w, x, y, z), body to world -> 3 x 3."""
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def rot_to_quat(R):
    """3 x 3 -> (w, x, y, z), w >= 0."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q if q[0] >= 0 else -q


def euler_to_quat(roll, pitch, yaw):
    """ZYX Euler (FRD to NED), as sim_node builds /sim/truth's quaternion."""
    hr, gr = math.cos(roll / 2), math.sin(roll / 2)
    hp, gp = math.cos(pitch / 2), math.sin(pitch / 2)
    hy, gy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([hr * hp * hy + gr * gp * gy, gr * hp * hy - hr * gp * gy,
                     hr * gp * hy + gr * hp * gy, hr * hp * gy - gr * gp * hy])


class Camera:
    """A calibrated camera on a drone: K, dist at (width, height), tilt (rad, up-positive), lever
    arm (FRD, m)."""

    def __init__(self, width, height, K, dist, tilt_rad, lever):
        self.width, self.height = int(width), int(height)
        self.K = np.asarray(K, float).reshape(3, 3)
        d = np.zeros(5)
        dd = np.asarray(dist if dist is not None else [], float).reshape(-1)[:5]
        d[:dd.size] = dd
        self.dist = d
        self.tilt = float(tilt_rad)
        self.lever = np.asarray(lever, float).reshape(3)
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        self.R_body_cv = np.array([[0.0, st, ct], [1.0, 0.0, 0.0], [0.0, ct, -st]])

    # ---- construction ----------------------------------------------------------------------

    @classmethod
    def from_calibration(cls, path):
        with open(path, encoding="utf-8") as f:
            c = json.load(f)
        return cls(c["image_width"], c["image_height"], c["camera_matrix"], c["distortion_coefficients"],
                   math.radians(float(c.get("camera_tilt_deg") or 0.0)), c.get("camera_offset_body_m") or [0, 0, 0])

    @classmethod
    def for_drone(cls, drone):
        return cls.from_calibration(os.path.join(REPO, "calibration", drone, "camera_intrinsics.json"))

    @classmethod
    def from_bundle(cls, bundle):
        """The detector's camera at the SENSOR's size: the bundle's K is at the tap width
        (camera_model scales fx, fy, cx, cy by tap / sensor, no half-pixel term), so it is scaled
        back by sensor / tap; the distortion is size-free."""
        v = bundle["vision"]
        K = v["detector"]["detect"]["K"]
        K = np.asarray(K if not isinstance(K[0], (int, float)) else np.reshape(K, (3, 3)), float).reshape(3, 3)
        cam = v["camera"]
        W, H = int(cam["width"]), int(cam["height"])
        tap = int(v.get("tap_width") or W)
        s = W / float(tap)
        K = K.copy()
        K[0, :] *= s
        K[1, :] *= s
        return cls(W, H, K, v["detector"]["detect"].get("dist") or [], float(bundle["est"]["host"]["camera_tilt_rad"]),
                   bundle["est"]["cam_offset"])

    def scaled(self, width):
        """The same camera fed at another width (camera_model's DET_CALIB_FRAME_W rule)."""
        s = width / float(self.width)
        K = self.K.copy()
        K[0, :] *= s
        K[1, :] *= s
        return Camera(int(round(self.width * s)), int(round(self.height * s)), K, self.dist, self.tilt, self.lever)

    # ---- geometry --------------------------------------------------------------------------

    def centre(self, p, R_wb):
        """The camera's centre in the world."""
        return np.asarray(p, float) + R_wb @ self.lever

    def R_world_cv(self, R_wb):
        """The OpenCV camera's axes in the world (columns)."""
        return R_wb @ self.R_body_cv

    def to_cam(self, X_world, p, R_wb):
        """World points (N, 3) -> OpenCV camera coordinates (N, 3)."""
        X = np.asarray(X_world, float).reshape(-1, 3)
        return (X - self.centre(p, R_wb)) @ self.R_world_cv(R_wb)

    def distort_norm(self, xy):
        """Ideal normalized (x, y) -> distorted normalized: cv2.projectPoints' model."""
        k1, k2, p1, p2, k3 = self.dist
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        return np.stack([x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                         y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], axis=-1)

    def undistort_norm(self, xyd, iters=30):
        """Distorted normalized -> ideal normalized, Newton's method on distort_norm (to 1e-12
        inside the picture's field)."""
        xyd = np.asarray(xyd, float)
        k1, k2, p1, p2, k3 = self.dist
        xy = xyd.copy()
        for _ in range(iters):
            x, y = xy[..., 0], xy[..., 1]
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
            drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2          # d rad / d r2
            f = self.distort_norm(xy) - xyd
            # the Jacobian of distort_norm
            a = rad + 2 * x * x * drad + 2 * p1 * y + 6 * p2 * x
            b = 2 * x * y * drad + 2 * p1 * x + 2 * p2 * y
            c = 2 * x * y * drad + 2 * p1 * x + 2 * p2 * y
            d = rad + 2 * y * y * drad + 6 * p1 * y + 2 * p2 * x
            det = a * d - b * c
            dx = (d * f[..., 0] - b * f[..., 1]) / det
            dy = (-c * f[..., 0] + a * f[..., 1]) / det
            xy = np.stack([x - dx, y - dy], axis=-1)
            if np.nanmax(np.abs(np.stack([dx, dy]))) < 1e-14:
                break
        return xy

    def field_norm(self):
        """The ideal normalized coordinates of the distorted picture's border: (xmin, xmax,
        ymin, ymax), and r2 at the picture's farthest corner."""
        W, H = self.width, self.height
        u = np.concatenate([np.arange(W), np.full(H, W - 1), np.arange(W)[::-1], np.zeros(H)]) * 1.0
        v = np.concatenate([np.zeros(W), np.arange(H), np.full(W, H - 1), np.arange(H)[::-1]]) * 1.0
        u = np.concatenate([u, [-0.5, W - 0.5, W - 0.5, -0.5]])
        v = np.concatenate([v, [-0.5, -0.5, H - 0.5, H - 0.5]])
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        xy = self.undistort_norm(np.stack([(u - cx) / fx, (v - cy) / fy], axis=-1))
        r2 = float(np.max(np.sum(xy ** 2, axis=-1)))
        return float(xy[:, 0].min()), float(xy[:, 0].max()), float(xy[:, 1].min()), float(xy[:, 1].max()), r2

    def project(self, X_world, p, R_wb):
        """World points -> (uv distorted pixels (N, 2), in_field (N,), z (N,)). `in_field`: in
        front of the camera and inside the field where the distortion model is monotonic (r2 up
        to 1.2 x the picture corner's), so a point far outside cannot fold back into the picture.
        """
        Xc = self.to_cam(X_world, p, R_wb)
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = Xc[:, :2] / z[:, None]
        r2max = 1.2 * self.field_norm_cached()[4]
        ok = (z > 1e-6) & (np.sum(xy ** 2, axis=1) <= r2max)
        uvn = self.distort_norm(np.where(ok[:, None], xy, 0.0))
        uv = np.stack([uvn[:, 0] * self.K[0, 0] + self.K[0, 2], uvn[:, 1] * self.K[1, 1] + self.K[1, 2]], axis=1)
        uv[~ok] = np.nan
        return uv, ok, z

    def field_norm_cached(self):
        if not hasattr(self, "_field"):
            self._field = self.field_norm()
        return self._field

    def in_image(self, uv):
        """Inside the picture (OpenCV pixel centres: -0.5 .. W-0.5)."""
        u, v = uv[:, 0], uv[:, 1]
        return np.isfinite(u) & (u >= -0.5) & (u <= self.width - 0.5) & (v >= -0.5) & (v <= self.height - 0.5)

    # ---- the render and the distortion -----------------------------------------------------

    def render_pinhole(self, margin=0.10, margin_deg=0.0):
        """The undistorted pinhole Gazebo renders: (width, height, f, cx, cy, hfov) with square
        pixels f at the real camera's larger focal length (the same scale at the centre), its
        field the real picture's undistorted extent with each half-angle `margin` wider and then
        `margin_deg` more (the camera stage's rolling shutter and exposure look outside the picture
        by the rotation over half the readout: tools/ros2/camera_stage.py), the size even so the
        centre (W - 1) / 2 is the render's own."""
        xmin, xmax, ymin, ymax, _ = self.field_norm_cached()
        f = float(max(self.K[0, 0], self.K[1, 1]))
        md = math.radians(margin_deg)
        hx = math.tan((1.0 + margin) * math.atan(max(-xmin, xmax)) + md)
        hy = math.tan((1.0 + margin) * math.atan(max(-ymin, ymax)) + md)
        W = 2 * int(math.ceil(f * hx))
        H = 2 * int(math.ceil(f * hy))
        return W, H, f, (W - 1) / 2.0, (H - 1) / 2.0, 2.0 * math.atan((W / 2.0) / f)

    def distort_map(self, render=None):
        """(map_x, map_y), float32 (height, width): for each pixel of the distorted picture, the
        pinhole render's pixel its ray lands on (cv2.remap's convention). `render`: the
        render_pinhole() tuple."""
        Wr, Hr, f, cxr, cyr, _ = render or self.render_pinhole()
        u, v = np.meshgrid(np.arange(self.width, dtype=float), np.arange(self.height, dtype=float))
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        xy = self.undistort_norm(np.stack([(u - cx) / fx, (v - cy) / fy], axis=-1))
        return (xy[..., 0] * f + cxr).astype(np.float32), (xy[..., 1] * f + cyr).astype(np.float32)

    def write_distort_map(self, path, render=None):
        render = render or self.render_pinhole()
        mx, my = self.distort_map(render)
        with open(path, "wb") as fh:
            fh.write(MAP_MAGIC)
            fh.write(np.array([self.width, self.height, render[0], render[1]], np.int32).tobytes())
            fh.write(np.ascontiguousarray(mx).tobytes())
            fh.write(np.ascontiguousarray(my).tobytes())
        return render

    def distort_image(self, pinhole_img, render=None):
        """The distorted picture from a pinhole render (what the relay does, in Python)."""
        import cv2
        mx, my = self.distort_map(render)
        return cv2.remap(pinhole_img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def read_distort_map(path):
    with open(path, "rb") as fh:
        if fh.read(8) != MAP_MAGIC:
            raise ValueError(f"{path}: not a distort map")
        w, h, rw, rh = (int(x) for x in np.frombuffer(fh.read(16), np.int32))
        mx = np.frombuffer(fh.read(w * h * 4), np.float32).reshape(h, w)
        my = np.frombuffer(fh.read(w * h * 4), np.float32).reshape(h, w)
    return (w, h, rw, rh), mx, my
