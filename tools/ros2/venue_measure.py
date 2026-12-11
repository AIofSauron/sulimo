#!/usr/bin/env python3
"""What the venue looks like to Gollum's camera, measured from a flown run: the gates' colour and
print, and a backdrop panorama -- the inputs of the sim's venue look (gazebo_world.py --look
venue, tools/ros2/venue/).

    python3 tools/ros2/venue_measure.py gate --run RUN --sightings V1PV2.parquet --out tools/ros2/venue
    python3 tools/ros2/venue_measure.py panorama --run RUN --out tools/ros2/venue

GATE. The sightings are tools/replay/v1pv2_frames.py's parquet of the run joined to its replay's
map fusion (--replay-dir), so `map_status` says which published sightings the map fusion matched
to a gate: those are certainly gates. Each matched sighting with a quad (`corners4`, 1920 px,
image-canonical TL TR BR BL; `slot_set` outer: the frame's outer border, inner: the opening) gives
the homography from the gate's face (metres, u right, v up, the opening's centre at 0: the outer
square +-1.349375, the opening +-0.7493) to the picture. Through it:

  * the BAR PIXELS: the face points of the four members with a margin of 10 % of a member's width
    off both of its edges (a quad corner a pixel or two off would otherwise mix in background);
    per sighting their median H, S, V (OpenCV: H 0-180 taken about red, S and V 0-255), and over
    all sightings the median of the pooled pixels and the spread of the per-sighting medians
    (standard deviation, IQR: the parity bar's 1 sigma);
  * the TEXTURE: the face rectified to 1024 x 1024 from close (range 2.5-8 m), nearly frontal
    (|az| < 20 deg) outer-quad sightings, their per-pixel median (gate_face_observed.png: the
    panel's print as the camera saw it). Its pixels are then classified panel or print and painted
    the two classes' measured medians (gate_face.png), so the texture carries the print's layout,
    not one sighting's lighting.

PANORAMA. Every Nth frame of the run is put on an equirectangular sphere by the board's estimated
attitude at its capture time (est.csv, the camera tilt the pad measured): rotation only, the
translation ignored (the backdrop is for the colours and the clutter a detector sees, not for
geometry). The map's gates, projected through the camera at the estimated pose and grown by 40 %,
are masked out, so the backdrop holds no gate a detector could take for one of the course's;
everything else (banners, signs, people, ceiling lights) stays. Per panorama pixel the mean of
the frames that saw it; holes inside the seen rows are inpainted, the rows above and below them
the mean colour of the nearest 20 seen rows.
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

OUT_H = 2.69875 / 2.0          # the outer square's half side, m (gt_corners.GATE_OUTER_M)
IN_H = 1.4986 / 2.0            # the opening's half side
BAR_W = OUT_H - IN_H
TEX = 1024
BINS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 18), (18, 30))


def face_to_px(uv):
    """Face metres (u right, v up) -> texture pixels (x right, y down) of a TEX square."""
    uv = np.asarray(uv, float)
    return np.stack([(uv[..., 0] / (2 * OUT_H) + 0.5) * TEX, (0.5 - uv[..., 1] / (2 * OUT_H)) * TEX], -1)


def face_square(h):
    """TL TR BR BL of a square of half side h on the face (as the picture shows the front)."""
    return np.array([[-h, h], [h, h], [h, -h], [-h, -h]], float)


def bar_points(n=40, margin=0.10):
    """Face points (N, 2) on the four members, `margin` of a member's width off both edges."""
    m = margin * BAR_W
    s = np.linspace(-OUT_H + m, OUT_H - m, n)        # along the top / bottom members
    t = np.linspace(-IN_H - m, IN_H + m, n)          # along the sides, between the top and bottom
    w = np.linspace(IN_H + m, OUT_H - m, max(4, n // 4))
    pts = []
    for sign in (1, -1):
        uu, vv = np.meshgrid(s, sign * w)
        pts.append(np.stack([uu.ravel(), vv.ravel()], -1))      # top / bottom
        uu, vv = np.meshgrid(sign * w, t)
        pts.append(np.stack([uu.ravel(), vv.ravel()], -1))      # right / left
    return np.concatenate(pts)


def bar_mask():
    """The members' texture pixels (TEX x TEX bool)."""
    y, x = np.mgrid[0:TEX, 0:TEX]
    u = (x + 0.5) / TEX * 2 * OUT_H - OUT_H
    v = OUT_H - (y + 0.5) / TEX * 2 * OUT_H
    return ~((np.abs(u) < IN_H) & (np.abs(v) < IN_H))


def homography(corners4, slot_set):
    """Face metres -> 1920 px picture, from a sighting's corners4 and slot_set (None if neither)."""
    import cv2
    c = np.asarray(corners4, float).reshape(4, 2)
    h = {"outer": OUT_H, "inner": IN_H}.get(slot_set)
    if h is None or not np.all(np.isfinite(c)):
        return None
    return cv2.getPerspectiveTransform(face_square(h).astype(np.float32), c.astype(np.float32))


def sample(img, H, pts):
    """BGR at the face points (bilinear); the points outside the picture dropped."""
    import cv2
    uv = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    h, w = img.shape[:2]
    ok = (uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1)
    uv = uv[ok].astype(np.float32)
    if len(uv) == 0:
        return np.zeros((0, 3), np.uint8)
    return cv2.remap(img, uv[:, 0].reshape(-1, 1), uv[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).reshape(-1, 3)


def bgr_to_hsv(bgr):
    import cv2
    return cv2.cvtColor(np.asarray(bgr, np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)


def hue_wrap(h):
    """OpenCV hues (0-180, circular) as -90..90 about red."""
    h = np.asarray(h, float)
    return np.where(h > 90, h - 180, h)


def hue_median(h):
    m = float(np.median(hue_wrap(h)))
    return m + 180 if m < 0 else m


def hsv_median(hsv):
    return [hue_median(hsv[:, 0]), float(np.median(hsv[:, 1])), float(np.median(hsv[:, 2]))]


def video_frames(mkv, wanted):
    """(file frame, BGR) for the file frames in `wanted` (a set), decoded in order, never seeked."""
    import cv2
    cap = cv2.VideoCapture(mkv)
    k, last = 0, max(wanted) if wanted else -1
    while k <= last:
        if k in wanted:
            ok, img = cap.read()
            if not ok:
                return
            yield k, img
        elif not cap.grab():
            return
        k += 1


def load_sightings(path):
    import pyarrow.parquet as pq
    cols = ["camera_frame", "published", "map_status", "map_gate", "corners4", "slot_set", "range_m", "az_deg"]
    return pq.read_table(path, columns=cols).to_pandas()


def srgb(hsv):
    import cv2
    return cv2.cvtColor(np.array([[hsv]], np.uint8), cv2.COLOR_HSV2RGB)[0, 0].tolist()


def gate(a):
    import cv2
    d = load_sightings(a.sightings)
    m = d[(d.map_status == "matched") & d.published & d.slot_set.isin(["outer", "inner"])]
    m = m[(m.range_m > 0) & (m.range_m <= a.max_range)]
    meta = json.load(open(os.path.join(a.run, "meta.json"), encoding="utf-8"))
    first = int(meta["video"]["first_frame"])
    by_k = {}
    for r in m.itertuples():
        by_k.setdefault(int(r.camera_frame) - first, []).append(r)
    pts = bar_points()
    A = cv2.getPerspectiveTransform(face_to_px(face_square(OUT_H)).astype(np.float32),
                                    face_square(OUT_H).astype(np.float32))      # texture px -> face m
    per, pooled, tex_stack = [], [], []
    for k, img in video_frames(os.path.join(a.run, "camera.mkv"), set(by_k)):
        for r in by_k[k]:
            H = homography(r.corners4, r.slot_set)
            if H is None:
                continue
            px = sample(img, H, pts)
            if len(px) < 0.8 * len(pts):
                continue
            hsv = bgr_to_hsv(px)
            per.append(hsv_median(hsv) + [float(r.range_m)])
            pooled.append(hsv[::4])
            if (r.slot_set == "outer" and 2.5 <= r.range_m <= 8.0 and abs(r.az_deg) < 20.0
                    and len(tex_stack) < a.max_texture_views and k % 3 == 0):
                tex_stack.append(cv2.warpPerspective(img, H @ A, (TEX, TEX),
                                                     flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP))
    if not per:
        raise SystemExit("venue_measure: no matched sighting with a quad")
    P = np.array(per, float)
    Pw = P.copy()
    Pw[:, 0] = hue_wrap(Pw[:, 0])
    allpx = np.concatenate(pooled)
    hw = np.abs(hue_wrap(allpx[:, 0]))
    red = (hw < 20) & (allpx[:, 1] > 90)
    white = (allpx[:, 1] < 70) & (allpx[:, 2] > np.percentile(allpx[:, 2], 60))
    res = {"source": {"run": os.path.abspath(a.run), "sightings": os.path.abspath(a.sightings),
                      "rule": "map_status matched, published, slot_set outer|inner, 0 < range_m <= %.1f" % a.max_range},
           "units": "OpenCV HSV: H 0-180 (medians taken about red, so 178 is just below 0), S and V 0-255",
           "n_sightings": len(per), "n_pixels": int(len(allpx)),
           "bar_hsv_median": hsv_median(allpx),
           "per_sighting_median": {"mean": Pw[:, :3].mean(0).tolist(), "std": Pw[:, :3].std(0).tolist(),
                                   "p25": np.percentile(Pw[:, :3], 25, 0).tolist(),
                                   "p75": np.percentile(Pw[:, :3], 75, 0).tolist()},
           "red_fraction": float(red.mean()), "white_fraction": float(white.mean()),
           "red_hsv_median": hsv_median(allpx[red]), "white_hsv_median": hsv_median(allpx[white]),
           "by_range": {}}
    for lo, hi in BINS:
        s = Pw[(P[:, 3] >= lo) & (P[:, 3] < hi)]
        if len(s):
            res["by_range"][f"{lo}-{hi}"] = {"n": int(len(s)), "median": np.median(s[:, :3], 0).tolist(),
                                             "std": s[:, :3].std(0).tolist()}
    for key in ("red", "white", "bar"):
        res[f"{key}_srgb"] = srgb(res[f"{key}_hsv_median"])
    os.makedirs(a.out, exist_ok=True)
    if tex_stack:
        med = np.median(np.stack(tex_stack), 0).astype(np.uint8)
        cv2.imwrite(os.path.join(a.out, "gate_face_observed.png"), med)
        hsv = cv2.cvtColor(med, cv2.COLOR_BGR2HSV)
        bars = bar_mask()
        # the print against the panel: the saturation's Otsu split over the members (the median
        # face is blurred by the quads' error, so a pixel is one or the other only past its edges)
        s_bars = hsv[..., 1][bars].reshape(-1, 1)
        thr, _ = cv2.threshold(s_bars, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        is_print = (hsv[..., 1] < thr).astype(np.uint8)
        is_print = cv2.morphologyEx(is_print, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        is_print[~bars] = 0
        pr = is_print.astype(bool)
        core_print = cv2.erode(is_print, np.ones((5, 5), np.uint8)).astype(bool)
        core_panel = cv2.erode((bars & ~pr).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        res["print_hsv_median_face"] = hsv_median(hsv[core_print])
        res["panel_hsv_median_face"] = hsv_median(hsv[core_panel])
        res["print_srgb"] = srgb(res["print_hsv_median_face"])
        # the panel painted the measured bar median (all matched sightings), the print the face's
        tex = np.where(pr[..., None], np.array(res["print_srgb"][::-1], np.uint8),
                       np.array(res["red_srgb"][::-1], np.uint8)).astype(np.uint8)
        tex[~bars] = 0                    # the opening: the mesh has no faces there
        cv2.imwrite(os.path.join(a.out, "gate_face.png"), tex)
        res["texture"] = {"views": len(tex_stack), "saturation_split": float(thr),
                          "print_fraction_of_bars": float(pr[bars].mean())}
    with open(os.path.join(a.out, "gate_albedo.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in res if k not in ("source", "by_range")}, indent=1))
    print(json.dumps(res["by_range"], indent=1))
    return res


# ------------------------------------------------------------------- the panorama ------
def read_csv(path, cols):
    import csv
    out = {c: [] for c in cols}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            for c in cols:
                out[c].append(float(r[c]) if r[c] not in ("", None) else math.nan)
    return {c: np.asarray(v) for c, v in out.items()}


def rot_ned_frd(roll, pitch, yaw):
    """R (body FRD -> world NED) from Z-Y-X Euler angles in radians."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def fill_stamps(stamps, lo, hi):
    """camera frame -> stamp for every frame lo <= f < hi: the recorded ones as they are, the
    others (0185's video begins at camera frame 30, its camera_frame records at 50) on the median
    frame interval from the nearest recorded frame. The replay never feeds an unrecorded frame;
    this only lets the sim picture it."""
    have = sorted(stamps)
    if len(have) < 2:
        return dict(stamps)
    dt = float(np.median(np.diff([stamps[f] for f in have]) / np.diff(have)))
    out = dict(stamps)
    for f in range(lo, hi):
        if f not in out:
            j = have[min(max(int(np.searchsorted(have, f)), 0), len(have) - 1)]
            out[f] = stamps[j] + (f - j) * dt
    return out


class RunPoses:
    """The board's estimate at each camera frame's capture time (camera_frame stamp + cam_dt)."""

    def __init__(self, run):
        meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
        self.first = int(meta["video"]["first_frame"])
        self.cam_dt = float(meta["args"]["cam_dt_ms"]) * 1e-3
        self.tilt_deg = float(meta["camera_pitch"]["tilt_deg"])
        cf = read_csv(os.path.join(run, "csv", "camera_frame.csv"), ["frame", "t_mono_s"])
        self.t_frame = fill_stamps(dict(zip(cf["frame"].astype(int).tolist(), cf["t_mono_s"].tolist())),
                                   self.first, self.first + int(meta["video"]["frames"]))
        e = read_csv(os.path.join(run, "csv", "est.csv"), ["t_mono_s", "px", "py", "pz", "roll_deg", "pitch_deg", "yaw_deg",
                                                           "armed"])
        self.e = e

    def at(self, camera_frame, clamp=False):
        """(t_cap, p NED, R FRD->NED, armed) or None outside the estimate. `clamp`: a frame before
        the estimate's first record (or after its last) takes that record's pose -- the drone on
        the pad before the estimator started."""
        t = self.t_frame.get(int(camera_frame))
        if t is None:
            return None
        return self.at_time(t + self.cam_dt, clamp)

    def t_cap(self, camera_frame):
        t = self.t_frame.get(int(camera_frame))
        return None if t is None else t + self.cam_dt

    def at_time(self, t, clamp=False):
        """The same at session time t (a capture time, or a moment inside an exposure)."""
        e = self.e
        i = int(np.searchsorted(e["t_mono_s"], t))
        if clamp and (i <= 0 or i >= len(e["t_mono_s"])):
            j = 0 if i <= 0 else len(e["t_mono_s"]) - 1
            R = rot_ned_frd(*(math.radians(e[c][j]) for c in ("roll_deg", "pitch_deg", "yaw_deg")))
            return t, np.array([e["px"][j], e["py"][j], e["pz"][j]]), R, bool(e["armed"][j] > 0.5)
        if i <= 0 or i >= len(e["t_mono_s"]):
            return None
        t0, t1 = e["t_mono_s"][i - 1], e["t_mono_s"][i]
        s = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        lerp = {c: e[c][i - 1] + s * (e[c][i] - e[c][i - 1]) for c in ("px", "py", "pz", "roll_deg", "pitch_deg")}
        dy = (e["yaw_deg"][i] - e["yaw_deg"][i - 1] + 180.0) % 360.0 - 180.0
        yaw = e["yaw_deg"][i - 1] + s * dy
        R = rot_ned_frd(math.radians(lerp["roll_deg"]), math.radians(lerp["pitch_deg"]), math.radians(yaw))
        return t, np.array([lerp["px"], lerp["py"], lerp["pz"]]), R, bool(e["armed"][i] > 0.5)


def gate_mask(cam, gates, p, R, grow=1.4):
    """1920 x 1080 uint8: 1 where a map gate (its outer square grown by `grow`) projects."""
    import cv2
    import gt_corners
    m = np.zeros((cam.height, cam.width), np.uint8)
    for g in gates:
        n, h, up = gt_corners.gate_axes(g)
        c = np.asarray(g["p"], float)
        k = gt_corners.GATE_OUTER_M / 2.0 * grow
        quad = np.array([c + sh * k * h + sv * k * up for sh, sv in ((-1, 1), (1, 1), (1, -1), (-1, -1))])
        Xc = cam.to_cam(quad, p, R)
        if np.all(Xc[:, 2] <= 0.05):
            continue
        if np.any(Xc[:, 2] <= 0.05):             # straddles the camera plane: mask the whole picture side
            Xc = Xc.copy()
            Xc[:, 2] = np.maximum(Xc[:, 2], 0.05)
        xy = Xc[:, :2] / Xc[:, 2:3]
        uv = np.stack([cam.K[0, 0] * xy[:, 0] + cam.K[0, 2], cam.K[1, 1] * xy[:, 1] + cam.K[1, 2]], -1)
        # undistorted corners: grown 40 % already covers the lens's bend across a gate
        cv2.fillConvexPoly(m, np.clip(uv, -5000, 5000).astype(np.int32), 1)
    return m


def panorama(a):
    import cv2
    import gt_corners
    import sim_camera
    run = a.run
    poses = RunPoses(run)
    cam = sim_camera.Camera.for_drone(a.drone)
    cam = sim_camera.Camera(cam.width, cam.height, cam.K, cam.dist, math.radians(poses.tilt_deg), cam.lever)
    gates = gt_corners.load_gates()
    W, H = a.width, a.width // 2
    el_lo, el_hi = math.radians(a.el_min), math.radians(a.el_max)
    rows = np.arange(H)
    el = (0.5 - (rows + 0.5) / H) * math.pi                          # +90 at the top
    keep = np.where((el >= el_lo) & (el <= el_hi))[0]
    az = ((np.arange(W) + 0.5) / W) * 2 * math.pi - math.pi           # -180..180, 0 = north at the centre
    AZ, EL = np.meshgrid(az, el[keep])
    D = np.stack([np.cos(EL) * np.cos(AZ), np.cos(EL) * np.sin(AZ), -np.sin(EL)], -1).reshape(-1, 3)   # NED
    acc = np.zeros((len(D), 3), np.float64)
    cnt = np.zeros(len(D), np.float64)
    floor = []
    first = poses.first
    meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
    n_file = int(meta["video"]["frames"])
    wanted = set(range(0, n_file, a.step))
    used = 0
    field = cam.field_norm_cached()
    for k, img in video_frames(os.path.join(run, "camera.mkv"), wanted):
        pr = poses.at(k + first)
        if pr is None:
            continue
        _t, p, R, armed = pr
        mask = gate_mask(cam, gates, p, R)
        Rwc = cam.R_world_cv(R)
        dc = D @ Rwc                                   # world rays in the camera's cv frame
        ok = dc[:, 2] > 0.05
        idx = np.where(ok)[0]
        xy = dc[idx, :2] / dc[idx, 2:3]
        inside = ((xy[:, 0] >= field[0]) & (xy[:, 0] <= field[1]) & (xy[:, 1] >= field[2]) & (xy[:, 1] <= field[3])
                  & (np.sum(xy ** 2, axis=1) <= field[4]))     # where the lens model is monotonic
        idx, xy = idx[inside], xy[inside]
        if len(idx) == 0:
            continue
        xyd = cam.distort_norm(xy)
        u = cam.K[0, 0] * xyd[:, 0] + cam.K[0, 2]
        v = cam.K[1, 1] * xyd[:, 1] + cam.K[1, 2]
        good = (u >= 0) & (u <= cam.width - 1) & (v >= 0) & (v <= cam.height - 1)
        idx, u, v = idx[good], u[good], v[good]
        good = mask[v.astype(int), u.astype(int)] == 0
        idx, u, v = idx[good], u[good], v[good]
        px = img[np.rint(v).astype(int), np.rint(u).astype(int)]      # nearest: the backdrop is coarser than a pixel
        acc[idx] += px
        cnt[idx] += 1
        used += 1
        if -p[2] > 0.8:
            # the floor: the lower picture's pixels whose rays meet the floor 3-12 m out, off the gates
            vv, uu = np.mgrid[cam.height // 2:cam.height:8, 0:cam.width:8]
            fl = img[vv, uu].reshape(-1, 3)[mask[vv, uu].reshape(-1) == 0]
            floor.append(fl[::7])
    have = (cnt > 0).reshape(len(keep), W)
    band = np.zeros((len(keep), W, 3), np.uint8)
    band[have] = np.clip(acc.reshape(len(keep), W, 3)[have] / cnt.reshape(len(keep), W)[have][:, None], 0, 255)
    # the rows the camera saw (a fifth of the row or more); above and below them the panorama is
    # the mean colour of the nearest 20 seen rows, uniform in azimuth (the sim's camera sees
    # neither: the ceiling is above its field, the floor plane hides the rest), so no streaks
    seen = np.where(have.mean(1) >= 0.2)[0]
    pano = np.zeros((H, W, 3), np.uint8)
    hole = np.zeros((H, W), np.uint8)
    lo, hi = keep[seen[0]], keep[seen[-1]]
    pano[lo:hi + 1] = band[seen[0]:seen[-1] + 1]
    hole[lo:hi + 1] = (~have[seen[0]:seen[-1] + 1]).astype(np.uint8)
    top = band[seen[0]:seen[0] + 20][have[seen[0]:seen[0] + 20]].mean(0)
    bot = band[seen[-1] - 19:seen[-1] + 1][have[seen[-1] - 19:seen[-1] + 1]].mean(0)
    pano[:lo] = top.astype(np.uint8)
    pano[hi + 1:] = bot.astype(np.uint8)
    pano = cv2.inpaint(pano, hole, 9, cv2.INPAINT_TELEA)
    el_seen = [float(np.degrees(el[keep[seen[-1]]])), float(np.degrees(el[keep[seen[0]]]))]
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(os.path.join(a.out, "venue_panorama.jpg"), pano, [cv2.IMWRITE_JPEG_QUALITY, 90])
    fl = bgr_to_hsv(np.concatenate(floor)) if floor else None
    res = {"source": os.path.abspath(run), "frames_used": used, "step": a.step, "width": W,
           "el_band_deg": [a.el_min, a.el_max], "el_seen_deg": el_seen,
           "hole_fraction_in_seen_rows": float(hole[lo:hi + 1].mean()),
           "camera_tilt_deg": poses.tilt_deg, "gate_mask_grow": 1.4,
           "floor_hsv_median": hsv_median(fl) if fl is not None else None,
           "floor_srgb": srgb(hsv_median(fl)) if fl is not None else None}
    with open(os.path.join(a.out, "venue_panorama.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return res


# ------------------------------------------------------------------- the signs ---------
SIGN_CLASSES = {
    # the A-frame banners and the floor signs of 0185's venue: red-orange (the "AI-GP" banners) and
    # white (JobsOhio, ANDURIL, DCL); thresholds on OpenCV HSV of the decoded picture
    "red": lambda h, s, v: ((h < 12) | (h > 170)) & (s > 110) & (v > 70),
    "white": lambda h, s, v: (s < 45) & (v > 140),
}
SIGN_W, SIGN_H = (0.3, 2.5), (0.25, 1.3)      # m: what a floor sign can measure
SIGN_RANGE = (1.5, 22.0)                       # m: where its foot can be read on the floor


def ray_world(cam, R, uv):
    """World (NED) unit rays of distorted pixels."""
    xy = cam.undistort_norm(np.stack([(uv[:, 0] - cam.K[0, 2]) / cam.K[0, 0], (uv[:, 1] - cam.K[1, 2]) / cam.K[1, 1]], -1))
    d = np.concatenate([xy, np.ones((len(xy), 1))], 1) @ cam.R_world_cv(R).T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def signs(a):
    """The floor signs as flat objects: blobs of the sign colours off the map's gates, their foot
    put on the floor through the board's estimated pose, clustered over the run; per cluster its
    place, size, facing (towards where it was seen from) and a texture cropped from its biggest view."""
    import cv2
    import gt_corners
    import sim_camera
    run = a.run
    poses = RunPoses(run)
    cam0 = sim_camera.Camera.for_drone(a.drone)
    cam = sim_camera.Camera(cam0.width, cam0.height, cam0.K, cam0.dist, math.radians(poses.tilt_deg), cam0.lever)
    gates = gt_corners.load_gates()
    meta = json.load(open(os.path.join(run, "meta.json"), encoding="utf-8"))
    n_file = int(meta["video"]["frames"])
    obs = []
    for k, img in video_frames(os.path.join(run, "camera.mkv"), set(range(0, n_file, a.step))):
        pr = poses.at(k + poses.first)
        if pr is None:
            continue
        _t, p, R, _armed = pr
        if -p[2] < 0.5:                      # on the pad: the pad itself is red, and it is in view
            continue
        c0 = cam.centre(p, R)
        mask_g = gate_mask(cam, gates, p, R, grow=1.4)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = (hsv[..., i].astype(int) for i in range(3))
        for cls, f in SIGN_CLASSES.items():
            m = (f(h, s, v) & (mask_g == 0)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, n):
                x, y, w, hh, area = st[i]
                if area < 300 or x <= 2 or y <= 2 or x + w >= cam.width - 3 or y + hh >= cam.height - 3:
                    continue
                foot = np.array([[x + w / 2.0, y + hh], [x, y + hh], [x + w, y + hh], [x + w / 2.0, y]], float)
                d = ray_world(cam, R, foot)
                if d[0, 2] <= 0.02:                  # the foot must look down onto the floor
                    continue
                lam = -c0[2] / d[0, 2]               # NED: the floor is pd = 0
                P = c0 + lam * d[0]
                rng = float(np.hypot(*(P - c0)[:2]))
                if not (SIGN_RANGE[0] <= rng <= SIGN_RANGE[1]):
                    continue
                PL, PR = c0 + lam * d[1], c0 + lam * d[2]
                width = float(np.linalg.norm((PR - PL)[:2]))
                # the top: the point on the vertical through P the top ray passes closest to
                horiz = math.hypot(d[3, 0], d[3, 1])
                height = float(-c0[2] - (rng * (d[3, 2] / max(horiz, 1e-6))))
                if not (SIGN_W[0] <= width <= SIGN_W[1] and SIGN_H[0] <= height <= SIGN_H[1]):
                    continue
                obs.append({"cls": cls, "k": k, "n": float(P[0]), "e": float(P[1]), "w": width, "h": height,
                            "cn": float(c0[0]), "ce": float(c0[1]), "area": int(area), "range": rng,
                            "bbox": [int(x), int(y), int(w), int(hh)]})
    # cluster: greedy on a 1.5 m radius, per class (one sign's foot moves ~1 m with the estimate)
    clusters = []
    for o in sorted(obs, key=lambda o: -o["area"]):
        for c in clusters:
            if c["cls"] == o["cls"] and math.hypot(o["n"] - c["n0"], o["e"] - c["e0"]) < 1.5:
                c["obs"].append(o)
                break
        else:
            clusters.append({"cls": o["cls"], "n0": o["n"], "e0": o["e"], "obs": [o]})
    keep = []
    for c in clusters:
        frames = {o["k"] for o in c["obs"]}
        if len(frames) < a.min_frames:
            continue
        O = c["obs"]
        n_, e_ = float(np.median([o["n"] for o in O])), float(np.median([o["e"] for o in O]))
        look = np.array([np.median([o["cn"] for o in O]) - n_, np.median([o["ce"] for o in O]) - e_])
        best = max(O, key=lambda o: o["area"])
        keep.append({"cls": c["cls"], "n": n_, "e": e_, "w": float(np.median([o["w"] for o in O])),
                     "h": float(np.median([o["h"] for o in O])), "facing_deg": float(math.degrees(math.atan2(look[1], look[0]))),
                     "frames": len(frames), "best": {"k": best["k"], "bbox": best["bbox"], "range": best["range"]}})
    # the textures: each sign's biggest view, cropped
    want = {s["best"]["k"] for s in keep}
    os.makedirs(os.path.join(a.out, "signs"), exist_ok=True)
    for k, img in video_frames(os.path.join(run, "camera.mkv"), want):
        for i, s in enumerate(keep):
            if s["best"]["k"] == k:
                x, y, w, hh = s["best"]["bbox"]
                crop = img[y:y + hh, x:x + w]
                s["saturated"] = float((crop.max(2) >= 250).mean())
                s["texture"] = f"signs/sign_{i:02d}.png"
                cv2.imwrite(os.path.join(a.out, s["texture"]), crop)
    # a blown-out blob (a lamp, a window) is not a sign
    dropped = [s for s in keep if s.get("saturated", 1.0) > 0.2]
    for s in dropped:
        os.remove(os.path.join(a.out, s["texture"]))
    keep = [s for s in keep if s.get("saturated", 1.0) <= 0.2]
    res = {"source": os.path.abspath(run), "step": a.step, "observations": len(obs), "clusters": len(clusters),
           "min_frames": a.min_frames, "signs": keep}
    with open(os.path.join(a.out, "signs.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(f"venue_measure: {len(obs)} sign sightings, {len(clusters)} clusters, {len(keep)} signs kept "
          f"({sum(s['cls'] == 'red' for s in keep)} red, {sum(s['cls'] == 'white' for s in keep)} white)")
    for s in keep:
        print(f"  {s['cls']:5s} N {s['n']:6.1f} E {s['e']:6.1f}  {s['w']:.2f} x {s['h']:.2f} m  facing {s['facing_deg']:6.1f}  "
              f"{s['frames']} frames")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sg = sub.add_parser("signs", help="the floor signs and banners as flat objects")
    sg.add_argument("--run", required=True)
    sg.add_argument("--out", required=True)
    sg.add_argument("--drone", default="gollum")
    sg.add_argument("--step", type=int, default=5)
    sg.add_argument("--min-frames", type=int, default=6)
    pp = sub.add_parser("panorama", help="the backdrop: the run's frames on a sphere, the gates masked")
    pp.add_argument("--run", required=True)
    pp.add_argument("--out", required=True)
    pp.add_argument("--drone", default="gollum")
    pp.add_argument("--step", type=int, default=5, help="every Nth file frame")
    pp.add_argument("--width", type=int, default=4096)
    pp.add_argument("--el-min", type=float, default=-8.0)
    pp.add_argument("--el-max", type=float, default=70.0)
    g = sub.add_parser("gate", help="the gates' colour and print from a run's matched sightings")
    g.add_argument("--run", required=True)
    g.add_argument("--sightings", required=True, help="v1pv2_frames.py's parquet of the run, joined (--replay-dir)")
    g.add_argument("--out", required=True)
    g.add_argument("--max-range", type=float, default=15.0)
    g.add_argument("--max-texture-views", type=int, default=150)
    a = ap.parse_args(argv)
    if a.cmd == "gate":
        gate(a)
    elif a.cmd == "panorama":
        panorama(a)
    elif a.cmd == "signs":
        signs(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
