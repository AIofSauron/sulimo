"""The simulator's camera (the Gollum calibration the training set was rendered with) and an EXTENDED distortion model, so a
point far outside the picture still has a pixel coordinate the network can regress and PnP can use.

The set's camera: 1920 x 1080 intrinsics (camera_gollum_1920.json = the bundle's 960-tap K scaled by 2, as
sim_camera.Camera.from_bundle does) and the five-coefficient OpenCV distortion. The pictures are 640 x 360 with the pixel-centre
convention u' = (u + 0.5) / 3 - 0.5 (tools/sim_data/coco_labels.py).

The polynomial distortion folds back beyond a radius, so tools/ros2/sim_camera.Camera.project refuses points outside 1.2 x the
picture corner's r^2 (they are "not projectable"). Here the distorted radius continues LINEARLY in the ideal radius beyond that
limit (value and slope matched), which is monotone, invertible in closed form, and equals the true model everywhere the true model
is usable. A target at 2 picture widths from the centre is then a number, not a hole.
"""
import json
import os
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FULL_W, FULL_H = 1920, 1080
OUT_W, OUT_H = 640, 360
SCALE = OUT_W / FULL_W
Z_MIN = 0.05                      # m: a point nearer the camera plane than this has no projection


def to_scaled(u):
    return (np.asarray(u, float) + 0.5) * SCALE - 0.5


def from_scaled(u):
    return (np.asarray(u, float) + 0.5) / SCALE - 0.5


@dataclass(frozen=True)
class GateCamera:
    K: np.ndarray            # 3 x 3 at 1920 x 1080
    dist: np.ndarray         # k1 k2 p1 p2 k3
    r_lim: float             # ideal normalised radius up to which the polynomial is used

    @staticmethod
    def load(path=None):
        path = path or os.path.join(HERE, "camera_gollum_1920.json")
        with open(path) as f:
            c = json.load(f)
        return GateCamera.from_K_dist(np.asarray(c["K"], float).reshape(3, 3), np.asarray(c["dist"], float))

    @staticmethod
    def from_K_dist(K, d):
        """A 1920 x 1080 K and the five coefficients k1 k2 p1 p2 k3, r_lim from the picture's farthest corner."""
        # the picture's farthest corner, in ideal normalised radius, times 1.2 in r2 (sim_camera.project's field)
        cam = GateCamera(K, d, 1.0)
        xy = cam._undistort_poly(np.array([[(-0.5 - K[0, 2]) / K[0, 0], (-0.5 - K[1, 2]) / K[1, 1]],
                                           [(FULL_W - 0.5 - K[0, 2]) / K[0, 0], (FULL_H - 0.5 - K[1, 2]) / K[1, 1]]]))
        r2 = float(np.max(np.sum(xy ** 2, axis=1)))
        return GateCamera(K, d, float(np.sqrt(1.2 * r2)))

    # ---- the polynomial (cv2.projectPoints' model) ----
    def _poly(self, xy):
        k1, k2, p1, p2, k3 = self.dist
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
        return np.stack([x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y], -1)

    def _undistort_poly(self, xyd, iters=40):
        k1, k2, p1, p2, k3 = self.dist
        xy = np.asarray(xyd, float).copy()
        for _ in range(iters):
            x, y = xy[..., 0], xy[..., 1]
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
            drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2
            f = self._poly(xy) - xyd
            a = rad + 2 * x * x * drad + 2 * p1 * y + 6 * p2 * x
            b = 2 * x * y * drad + 2 * p1 * x + 2 * p2 * y
            d = rad + 2 * y * y * drad + 6 * p1 * y + 2 * p2 * x
            det = a * d - b * b
            xy = xy - np.stack([(d * f[..., 0] - b * f[..., 1]) / det, (-b * f[..., 0] + a * f[..., 1]) / det], -1)
        return xy

    def _radial_scale(self, r):
        """d(r)/r of the polynomial's radial part along a ray (tangential terms are tiny and applied only inside r_lim)."""
        k1, k2, _, _, k3 = self.dist
        r2 = r * r
        return 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3

    def distort(self, xy):
        """Ideal normalised (x, y) -> distorted normalised, with the linear continuation beyond r_lim."""
        xy = np.asarray(xy, float)
        r = np.linalg.norm(xy, axis=-1)
        inside = self._poly(xy)
        k1, k2, _, _, k3 = self.dist
        rl = self.r_lim
        rad_l = self._radial_scale(rl)
        drad_l = k1 + 2 * k2 * rl ** 2 + 3 * k3 * rl ** 4          # d rad / d r2
        slope = rad_l + 2 * rl * rl * drad_l                        # d(r_d)/dr at rl
        r_d_l = rl * rad_l
        with np.errstate(divide="ignore", invalid="ignore"):
            ext = xy * ((r_d_l + slope * (r - rl)) / r)[..., None]
        return np.where((r <= rl)[..., None], inside, ext)

    def undistort(self, xyd):
        """Distorted normalised -> ideal normalised (the inverse of distort, closed form beyond the limit)."""
        xyd = np.asarray(xyd, float)
        rd = np.linalg.norm(xyd, axis=-1)
        k1, k2, _, _, k3 = self.dist
        rl = self.r_lim
        rad_l = self._radial_scale(rl)
        drad_l = k1 + 2 * k2 * rl ** 2 + 3 * k3 * rl ** 4
        slope = rad_l + 2 * rl * rl * drad_l
        r_d_l = rl * rad_l
        inside = self._undistort_poly(xyd)
        with np.errstate(divide="ignore", invalid="ignore"):
            ext = xyd * ((rl + (rd - r_d_l) / slope) / rd)[..., None]
        return np.where((rd <= r_d_l)[..., None], inside, ext)

    # ---- pixels ----
    def project(self, Xc):
        """Camera-frame points (N, 3) -> (u, v) at the 640 x 360 picture (pixel-centre), and a mask of points in front of the camera."""
        Xc = np.asarray(Xc, float)
        z = Xc[..., 2]
        ok = z > Z_MIN
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = Xc[..., :2] / np.where(ok, z, 1.0)[..., None]
        d = self.distort(xy)
        u = d[..., 0] * self.K[0, 0] + self.K[0, 2]
        v = d[..., 1] * self.K[1, 1] + self.K[1, 2]
        uv = np.stack([to_scaled(u), to_scaled(v)], -1)
        return np.where(ok[..., None], uv, np.nan), ok

    def unproject(self, uv):
        """Pixels of the 640 x 360 picture -> ideal normalised coordinates (x/z, y/z)."""
        uv = np.asarray(uv, float)
        u, v = from_scaled(uv[..., 0]), from_scaled(uv[..., 1])
        xyd = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1]], -1)
        return self.undistort(xyd)

    def K_out(self):
        """The 640 x 360 picture's pinhole K (for solvePnP on undistorted points scaled to this picture)."""
        K = self.K.copy()
        K[0, :] *= SCALE
        K[1, :] *= SCALE
        K[0, 2] = (self.K[0, 2] + 0.5) * SCALE - 0.5
        K[1, 2] = (self.K[1, 2] + 0.5) * SCALE - 0.5
        return K


# ---- a recorded run's own camera ----
# The training camera above is gollum's, and every sim picture was rendered with it. A REAL picture must be solved through the
# camera that took it (frodo's lens differs from gollum's by 2.5-5 px across the 640 picture and 0.74 % in focal length:
# diagnostics/2026-10-25_camera_model_audit/report.md M2). for_log resolves it the way the board does (flight_client/camera_model:
# calibration/<drone>/camera_intrinsics.json) plus the replay's per-run archive (tools/replay/log_calibration.py: gollum runs
# <= 0169 flew the pre-recalibration file). Only geometry changes: the network input is the picture as recorded either way.
# NOT the pose head's ray frame (pose_head.ray_rotations): that is the training camera by construction (ML_POSE_ESTIMATION.md §6).
REPO = os.path.dirname(os.path.dirname(HERE))
SAME_K_PX, SAME_DIST = 1e-3, 1e-9      # a calibration this close to the training camera IS it (gollum's live file: 2.3e-5 px in fy)


def _log_calibration_module():
    """tools/replay/log_calibration.py by path (stdlib only; importing it by name would need tools/replay on sys.path)."""
    import importlib.util
    path = os.path.join(REPO, "tools", "replay", "log_calibration.py")
    spec = importlib.util.spec_from_file_location("log_calibration", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def from_calibration(path):
    """calibrate_camera.py's JSON (camera_matrix, distortion_coefficients, image_width x image_height = 1920 x 1080) -> GateCamera.
    When it is the training camera to SAME_K_PX / SAME_DIST, GateCamera.load() itself (gollum's live file is camera_gollum_1920.json
    rounded differently: the training camera's numbers stay bit-exact on gollum logs)."""
    with open(path) as f:
        c = json.load(f)
    if (int(c["image_width"]), int(c["image_height"])) != (FULL_W, FULL_H):
        raise ValueError("%s: %s x %s, GateCamera is %d x %d" % (path, c["image_width"], c["image_height"], FULL_W, FULL_H))
    K = np.asarray(c["camera_matrix"], float).reshape(3, 3)
    d = np.asarray(c.get("distortion_coefficients") or np.zeros(5), float).reshape(-1)
    if d.size > 5 and np.any(d[5:] != 0.0):
        raise ValueError("%s: %d distortion coefficients, GateCamera models k1 k2 p1 p2 k3" % (path, d.size))
    d = np.pad(d, (0, max(0, 5 - d.size)))[:5]
    tr = GateCamera.load()
    if np.max(np.abs(K - tr.K)) <= SAME_K_PX and np.max(np.abs(d - tr.dist)) <= SAME_DIST:
        return tr
    return GateCamera.from_K_dist(K, d)


def for_log(run_dir=None, drone=None, run_no=None, calibration=None):
    """(GateCamera, source) for the pictures of one recorded run.
    calibration: that file. Else drone (default: run_dir's parent folder, Logs/<drone>/<NNNN>_auto) and run_no (default: run_dir's
    number) -> log_calibration.log_calibration. No drone, or a drone with no calibration file -> the training camera, with the
    reason in `source` (sim pictures, frame folders not under a drone's log folder)."""
    if calibration:
        cam = from_calibration(calibration)
        return cam, ("training camera (= %s)" % calibration) if _is_training(cam) else calibration
    lc = _log_calibration_module()
    if drone is None and run_dir:
        drone = os.path.basename(os.path.dirname(os.path.abspath(run_dir)))
    if run_no is None and run_dir:
        run_no = lc.run_number(run_dir)
    path = lc.log_calibration(drone, run_no) if drone else None
    if path is None:
        return GateCamera.load(), "training camera (no calibration for drone %r)" % (drone,)
    cam = from_calibration(path)
    return cam, ("training camera (= %s)" % path) if _is_training(cam) else path


def _is_training(cam):
    tr = GateCamera.load()
    return bool(np.array_equal(cam.K, tr.K) and np.array_equal(cam.dist, tr.dist))


def in_picture(uv, margin=0.0):
    u, v = uv[..., 0], uv[..., 1]
    return np.isfinite(u) & np.isfinite(v) & (u >= -0.5 - margin) & (u <= OUT_W - 0.5 + margin) & (v >= -0.5 - margin) & (v <= OUT_H - 0.5 + margin)
