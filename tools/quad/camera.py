"""The drone's camera along a timed flight: a drone's calibrated pinhole, tilted up on its mount, and
which gates it has in its picture.

    cam = camera.load("gollum", tilt_deg=20.0)      # calibration/gollum/camera_intrinsics.json, 20 deg up
    u, v, z = cam.project(p, R, X)                  # the pixels of world points X from body poses (p, R)
    vis = camera.visibility(cam, path, s, p, R)     # each crossing's gate in the picture on its approach

The camera is the stack's (flight_client/camera_model.py): the optical axis is body x turned up by
the mount's tilt (`camera_tilt_deg`, up-positive, relative to the body), the lens at the lever arm
`camera_offset_body_m` (FRD). `tilt_deg` replaces the file's tilt: a racing quad's camera is tilted
up so that, pitched forward at speed, it still looks ahead. The picture is the calibration's image
through a pinhole, without the lens's distortion (Gollum's moves its corners by under 1 %).

What a picture holds: a point at least 0.3 m in front of the lens whose pixel is inside the image.
A gate is SEEN (a bearing) when its opening's centre is in the picture, and WHOLE (the corners, a
range) when the frame's four outer corners all are.

On a crossing's approach (the frames where it is the next crossing, as the handoff law counts them,
and its opening's centre is near_m to far_m away: 3-15 m), `visibility` counts the frames with the
gate seen and whole. Inside 3 m the frame (2.7 m) no longer fits in Gollum's picture (46 deg high).
The gate under 9t (9b) has no approach: the path loops down to it from 9t, 2.7 m above, so it is
never 3 m away while it is next, whatever the camera.
"""
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
OUTER = 2.69875                       # the frame's outside, m (fly.GATE, tools/ros2/bundle.py sim.gate)
SIM = dict(fx=320.0, fy=320.0, cx=320.0, cy=180.0, width=640, height=360, tilt_deg=1.45)   # camera_model.SIM_*


@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    tilt_deg: float = 0.0             # up-positive, relative to the body
    offset: np.ndarray = field(default_factory=lambda: np.zeros(3))      # the lens, body FRD, m
    name: str = "camera"
    min_z: float = 0.3                # m in front of the lens

    def __post_init__(self):
        self.offset = np.asarray(self.offset, float)
        c = math.radians(self.tilt_deg)
        # body -> camera: x right (body y), y down, z the optical axis (body x turned up by the tilt)
        self.M = np.array([[0.0, 1.0, 0.0], [math.sin(c), 0.0, math.cos(c)], [math.cos(c), 0.0, -math.sin(c)]])

    def fov_deg(self):
        """(across, up from the axis, down from the axis), degrees."""
        return (math.degrees(math.atan(self.cx / self.fx) + math.atan((self.width - self.cx) / self.fx)),
                math.degrees(math.atan(self.cy / self.fy)), math.degrees(math.atan((self.height - self.cy) / self.fy)))

    def describe(self, tilt=True):
        across, up, down = self.fov_deg()
        return (f"{self.name} ({self.width} x {self.height}, {across:.0f} deg across, {up:.0f} up / {down:.0f} down "
                f"from the axis)" + (f", tilted up {self.tilt_deg:.1f} deg" if tilt else ""))

    def project(self, p, R, X):
        """Pixels u, v and the depth z along the axis of world points X (NED), seen from body poses:
        p (N, 3), R (N, 3, 3) body to world, X (N, 3) or (N, K, 3). Each (N,) or (N, K)."""
        p, R, X = np.asarray(p, float), np.asarray(R, float), np.asarray(X, float)
        lens = p + R @ self.offset
        one = X.ndim == 2
        X = X[:, None, :] if one else X
        body = np.einsum("nji,nkj->nki", R, X - lens[:, None, :])
        c = body @ self.M.T
        z = c[..., 2]
        zs = np.where(z > 1e-9, z, 1e-9)
        u, v = self.fx * c[..., 0] / zs + self.cx, self.fy * c[..., 1] / zs + self.cy
        return (u[:, 0], v[:, 0], z[:, 0]) if one else (u, v, z)

    def in_picture(self, p, R, X):
        u, v, z = self.project(p, R, X)
        return (z >= self.min_z) & (u >= 0.0) & (u < self.width) & (v >= 0.0) & (v < self.height)


def load(spec="gollum", tilt_deg=None):
    """A drone's camera (calibration/<drone>/camera_intrinsics.json), a calibration file's, or 'sim'
    (the stack's sim pinhole, Gazebo's: 640 x 360, fx 320, 90 deg across, 1.45 deg up, at the body's
    origin). tilt_deg: the mount's tilt; None keeps the file's."""
    if spec == "sim":
        d = dict(SIM)
        if tilt_deg is not None:
            d["tilt_deg"] = float(tilt_deg)
        return Camera(name="sim", **d)
    path = spec if os.path.isfile(spec) else os.path.join(REPO, "calibration", spec, "camera_intrinsics.json")
    with open(path, encoding="utf-8") as fh:
        cal = json.load(fh)
    K = np.asarray(cal["camera_matrix"], float)
    name = spec if not os.path.isfile(spec) else os.path.splitext(os.path.basename(spec))[0]
    return Camera(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], width=int(cal["image_width"]),
                  height=int(cal["image_height"]),
                  tilt_deg=float(cal.get("camera_tilt_deg") or 0.0) if tilt_deg is None else float(tilt_deg),
                  offset=cal.get("camera_offset_body_m") or [0.0, 0.0, 0.0], name=name)


def corners(centre, axis, outer=OUTER):
    """The frame's four outer corners (4, 3), NED, of an opening at `centre` with through-axis `axis`."""
    ax = np.array([axis[0], axis[1], 0.0])
    ax /= np.linalg.norm(ax)
    up = np.array([0.0, 0.0, -1.0])
    left = np.cross(up, ax)
    h = outer / 2.0
    return np.array([centre + h * (a * left + b * up) for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def visibility(cam, path, s, p, R, near_m=3.0, far_m=15.0):
    """The gates in cam's picture along a flight: stations s (N,), positions p (N, 3), attitudes
    R (N, 3, 3), one row a camera frame. Returns a dict:

        crossings   per crossing: (k, label, frames on its approach, share seen, share whole)
        seen, whole the shares over every approach's frames together
        any_whole   the share of all frames with some gate whole in the picture near_m..far_m away
        k, v, in_   per frame: the next crossing (len(s_cross) past the last), the vertical pixel of
                    its opening's centre, and whether that centre is in the picture
    """
    prog = path.progress()
    s_cross = np.asarray(prog.s_cross, float)
    n_cross = len(s_cross)
    k = np.searchsorted(s_cross, np.asarray(s, float), side="right")
    pos = np.array(prog.pos_of_open, float)
    cor = np.array([corners(c, a) for c, a in zip(prog.pos_of_open, prog.axis_of_open)])      # (n_open, 4, 3)
    o = np.array([prog.opening_of[min(i, n_cross - 1)] for i in k])
    centre = pos[o]
    u, v, z = cam.project(p, R, centre)
    seen = (z >= cam.min_z) & (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
    whole = cam.in_picture(p, R, cor[o]).all(axis=1)
    dist = np.linalg.norm(centre - p, axis=1)
    appr = (k < n_cross) & (dist >= near_m) & (dist <= far_m)
    rows = []
    for i in range(n_cross):
        m = appr & (k == i)
        n = int(m.sum())
        rows.append((i, str(prog.lap_gate_of[i]), n, float(seen[m].mean()) if n else math.nan,
                     float(whole[m].mean()) if n else math.nan))
    # any gate whole in the picture, near_m..far_m away: the ranged fixes the map fusion could have
    n_open = len(pos)
    all_c = np.broadcast_to(cor.reshape(1, n_open * 4, 3), (len(p), n_open * 4, 3))
    whole_any = cam.in_picture(p, R, all_c).reshape(len(p), n_open, 4).all(axis=2)
    d_all = np.linalg.norm(pos[None, :, :] - p[:, None, :], axis=2)
    any_whole = (whole_any & (d_all >= near_m) & (d_all <= far_m)).any(axis=1)
    return dict(crossings=rows, seen=float(seen[appr].mean()) if appr.any() else math.nan,
                whole=float(whole[appr].mean()) if appr.any() else math.nan, any_whole=float(any_whole.mean()),
                k=k, v=np.where(z > 0, v, np.nan), in_=seen, near_m=near_m, far_m=far_m, n_frames=len(s))


def report(cam, vis):
    """visibility()'s lines of text."""
    rows = [r for r in vis["crossings"] if r[2]]
    blind = [r for r in vis["crossings"] if not r[2]]
    worst_s, worst_w = min(rows, key=lambda r: r[3]), min(rows, key=lambda r: r[4])
    lines = [f"camera      {cam.describe()}; on each crossing's approach ({vis['near_m']:g}-{vis['far_m']:g} m), flown:",
             f"            the gate seen (its centre in the picture) {vis['seen']:.0%} of the frames, the worst crossing "
             f"{worst_s[3]:.0%} ({worst_s[0]}: gate {worst_s[1]}); whole (its four corners) {vis['whole']:.0%}, the worst "
             f"{worst_w[4]:.0%} ({worst_w[0]}: gate {worst_w[1]})",
             f"            any gate whole in the picture {vis['near_m']:g}-{vis['far_m']:g} m away: {vis['any_whole']:.0%} of "
             f"{vis['n_frames']} frames"]
    if blind:
        lines.append(f"            no approach (never {vis['near_m']:g} m away while next): "
                     + ", ".join(f"{i} (gate {lab})" for i, lab, *_ in blind))
    return lines
