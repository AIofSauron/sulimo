#!/usr/bin/env python3
"""flight_detections.py: a flight's OWN detections drawn on its camera.mkv, 640 x 360 (the 360p cap), H.264.

    python tools/video/flight_detections.py legolas/latest:4 --out-dir DIR      # the four newest NNNN_auto runs
    python tools/video/flight_detections.py legolas/0015 RUN_DIR --out-dir DIR [--stills auto|none|F,F] [--flightlogs ROOT]

RUN: a run directory or DRONE/NNNN, DRONE/latest[:N] under the pulled runs' root (tools/flight_run.py). Writes
DIR/<drone>_<NNNN>[_<lapNN>]_detections_360p.mp4 per run, and with --stills auto three PNGs beside it (COURSE at 25, 50, 75 %).
Needs camera.mkv, csv/ (./sync-drone.sh DRONE export) and bundle.json; ffmpeg on the PATH.

What is drawn is csv/mapgate.csv: every sighting the live graph (ml_gsc: the main net and GSC) offered the estimator, with the
fusion's verdict. Nothing is detected again. The log keeps no pixel corners, so each sighting is the gate as the fusion took it,
reprojected (native/eskf/fusion_host.cpp writes range_m = |pos_body|, az = atan2(y, x), el = atan2(z, x), so pos_body is exact;
pos_body and the normal are after the pad's retilt, so the camera is the bundle's lens, vision.detector.detect K and dist at the
960 tap, and cam_off, at the tilt the pad measured: the camera_pitch event). A row's picture: camera_frame.t_mono_s minus the
capture offset, measured on the log (22 ms on Legolas 0012-0015); camera.mkv's file index is the camera frame (camera_video.json
first_frame 0; checked by PTS on 0015).
  GREEN   the main net, accepted with its range: the opening and the outer ring, turned by the row's normal
  VIOLET  the main net, accepted as a bearing only (range untrusted, so no size)
  ORANGE  GSC (amodal+gsc+kN), accepted: a circle at the gate's centre, the opening's size at that range
  RED     any row the fusion rejected, its status beside it; a triangle on the border: a gate whose centre is off the picture
  GREY    the course map's openings seen from the ESTIMATED pose at that picture: where the estimator believed the gates were
"redo:" rows (an out-of-sequence fusion's re-offers) are not drawn a second time. Printed per run: the self-check, the distance
between each accepted ranged gate's centre and its map gate seen from the estimate (median 3.9-4.6 px on Legolas 0012-0015).
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import flight_run  # noqa: E402

OUTER_M, INNER_M = 2.69875, 1.4986          # tools/replay/v3_works_bar.py (the bundle's corners.outer_m / inner_m)
W, H = 640, 360
GREEN, VIOLET, ORANGE, RED, GREY, WHITE = (60, 220, 60), (230, 90, 200), (0, 165, 255), (40, 40, 255), (170, 170, 170), (255, 255, 255)


def rwb(roll, pitch, yaw):
    """body -> world (NED), ZYX Euler"""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def cam_B(tilt_rad):
    """camera (x right, y down, z forward) -> body, the camera tilted up by tilt_rad (v3_works_bar.det_cam)"""
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    to_module = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    to_body = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return to_body @ to_module


def pos_body(r, az_deg, el_deg):
    """mapgate's range / az / el back to the sighting's pos_body (fusion_host.cpp: az = atan2(y, x), el = atan2(z, x))"""
    a, e = math.radians(az_deg), math.radians(el_deg)
    ta, te = math.tan(a), math.tan(e)
    x = math.copysign(r / math.sqrt(1.0 + ta * ta + te * te), math.cos(a))
    return np.array([x, x * ta, x * te])


def tap_to_640(uv):
    """960 tap pixels -> 1920 (2u + 0.5, cv2.resize's pixel centres) -> 640 ((u + 0.5) / 3 - 0.5)"""
    return (np.asarray(uv, float) * 2.0 + 0.5 + 0.5) / 3.0 - 0.5


class Cam:
    def __init__(self, K, dist, B, off):
        self.K, self.dist, self.B, self.off = K, dist, B, off
        self.f640 = K[0, 0] * 2.0 / 3.0

    @classmethod
    def from_bundle(cls, bundle, tilt_deg):
        det = bundle["vision"]["detector"]
        K = np.asarray(det["detect"]["K"], float)
        dist = np.asarray(det["detect"]["dist"], float).reshape(-1)
        off = np.asarray(det["classical"]["cam_off"], float) if det["classical"].get("cam_offset_active", True) else np.zeros(3)
        return cls(K, dist, cam_B(math.radians(tilt_deg)), off)

    def to_cam(self, p_body):
        return self.B.T @ (np.asarray(p_body, float) - self.off)

    def project_cam(self, P):
        """camera-frame points (N x 3) -> 640 x 360 pixels"""
        uv, _ = cv2.projectPoints(np.asarray(P, float).reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return tap_to_640(uv.reshape(-1, 2))

    def squares(self, c, n, up_hint):
        """the opening and the outer ring (4 corners each, 640 px) around camera-frame centre c, facing n; None when behind"""
        n = n / np.linalg.norm(n)
        up = up_hint - (up_hint @ n) * n
        if np.linalg.norm(up) < 1e-6:
            up = np.array([0.0, -1.0, 0.0]) + n[1] * n
        up /= np.linalg.norm(up)
        side = np.cross(up, n)
        out = []
        for h in (INNER_M / 2, OUTER_M / 2):
            P = np.array([c + h * (sx * side + sy * up) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            out.append(None if (P[:, 2] <= 0.1).any() else self.project_cam(P))
        return out


def poly(img, pts, col, th):
    if pts is None or not np.isfinite(pts).all() or np.abs(pts).max() > 5000:
        return
    cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], True, col, th, cv2.LINE_AA, shift=4)


def tag(img, xy, text, col, scale=0.33, clamp=True):
    x, y = (int(np.clip(xy[0], 2, W - 60)), int(np.clip(xy[1], 12, H - 22))) if clamp else (int(xy[0]), int(xy[1]))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def edge_marker(img, uv, col, text):
    """a point off the picture: a triangle on the border pointing at it"""
    cx, cy = W / 2, H / 2
    d = np.array([uv[0] - cx, uv[1] - cy])
    if not np.isfinite(d).all() or np.linalg.norm(d) < 1e-6:
        return
    s = min((W / 2 - 8) / abs(d[0]) if d[0] else 1e9, (H / 2 - 22) / abs(d[1]) if d[1] else 1e9)
    p = np.array([cx, cy]) + d * s
    u = d / np.linalg.norm(d)
    v = np.array([-u[1], u[0]])
    tri = np.array([p + 7 * u, p - 4 * u + 5 * v, p - 4 * u - 5 * v])
    cv2.fillPoly(img, [np.round(tri).astype(np.int32)], col, cv2.LINE_AA)
    tag(img, p - 14 * u + np.array([-8, 4]), text, col, 0.3)


def off_picture_point(cam, c):
    return cam.project_cam(c[None, :])[0] if c[2] > 0.05 else np.array([W / 2 + c[0] * 1e3, H / 2 + c[1] * 1e3])


def capture_frames(cf, mg):
    """each mapgate row's camera frame: the capture offset (camera_frame log time - t_cap) measured on the log, then the nearest
    picture within 2 ms (-1: none). Returns (frames, offset_s, capture time per camera frame)."""
    cft = cf.t_mono_s.to_numpy(float)
    tc = np.unique(mg.t_cap.to_numpy(float))
    if not len(tc):
        return np.zeros(0, int), 0.0, dict(zip(cf.frame.to_numpy(int), cft))
    guess = []
    for t in tc[:: max(1, len(tc) // 400)]:                 # the offset: the mode of (next picture's log time - t_cap)
        k = int(np.searchsorted(cft, t))
        if k < len(cft):
            guess.append(round(cft[k] - t, 4))
    offset = float(pd.Series(guess).mode().iloc[0]) if guess else 0.0
    capt = cft - offset
    tcap = mg.t_cap.to_numpy(float)
    k = np.clip(np.searchsorted(capt, tcap), 1, len(capt) - 1)
    k = np.where(np.abs(capt[k] - tcap) < np.abs(capt[k - 1] - tcap), k, k - 1)
    err = np.abs(capt[k] - tcap)
    frames = np.where(err < 0.002, cf.frame.to_numpy(int)[k], -1)
    if (err < 0.002).any():
        offset += float(np.median((capt[k] - tcap)[err < 0.002]))
    return frames, offset, dict(zip(cf.frame.to_numpy(int), cft - offset))


def render(run, out_dir, stills="auto", max_frames=0):
    R = flight_run.load(run)
    d = R["run"]
    for need in ("camera.mkv", "bundle.json", os.path.join("csv", "mapgate.csv"), os.path.join("csv", "camera_frame.csv"),
                 os.path.join("csv", "est.csv")):
        if not os.path.isfile(os.path.join(d, need)):
            raise SystemExit(f"flight_detections: {os.path.join(d, need)} is missing")
    label = R["label"]
    cam = Cam.from_bundle(R["bundle"], R["tilt_deg"])
    print(f"[{label}] lens: the bundle's tap K fx {cam.K[0, 0]:.1f}, cam_off {cam.off.tolist()}; tilt {R['tilt_deg']:.2f} deg, "
          f"{R['tilt_source']} (file {R['tilt_file_deg']:.2f})")
    pht = np.array([p[0] for p in R["phases"]])
    phn = [p[1] for p in R["phases"]]
    t0 = R["t_course"] if R["t_course"] is not None else R["t_takeoff"]
    t0_name = "COURSE" if R["t_course"] is not None else "TAKEOFF"

    cf = pd.read_csv(os.path.join(d, "csv", "camera_frame.csv"))
    mg = pd.read_csv(os.path.join(d, "csv", "mapgate.csv"))
    redo = mg.status.astype(str).str.startswith("redo:")
    n_redo = int(redo.sum())
    mg = mg[~redo].copy()
    mg["frame"], offset, frame_t = capture_frames(cf, mg)
    print(f"[{label}] capture offset {offset * 1e3:.3f} ms; {len(mg)} rows on {mg[mg.frame >= 0].frame.nunique()} pictures; "
          f"{int((mg.frame < 0).sum())} rows with no picture within 2 ms; {n_redo} redo rows not drawn")

    est = pd.read_csv(os.path.join(d, "csv", "est.csv"))
    et = est.t_mono_s.to_numpy(float)
    E = {c: est[c].to_numpy(float) for c in ("px", "py", "pz", "vx", "vy", "vz", "roll_deg", "pitch_deg", "sig_p")}
    E["yaw"] = np.unwrap(np.radians(est.yaw_deg.to_numpy(float)))

    def est_at(t):
        g = lambda c: float(np.interp(t, et, E[c]))
        return dict(p=np.array([g("px"), g("py"), g("pz")]), v=np.array([g("vx"), g("vy"), g("vz")]), sig=g("sig_p"),
                    R=rwb(math.radians(g("roll_deg")), math.radians(g("pitch_deg")), float(np.interp(t, et, E["yaw"]))))

    openings = {k: (np.asarray(c, float), np.asarray(a, float)) for k, (c, a) in flight_run.course_map(R["course"]).items()} \
        if R["course"] else {}

    tag_ = re.search(r"(lap\d+)", R["table"] or "")
    base = f"{R['drone']}_{R['number']}" + (f"_{tag_.group(1)}" if tag_ else "") + "_detections_360p"
    out = os.path.join(out_dir, base + ".mp4")
    if stills == "auto":
        a_, b_ = (R["t_course"], R["t_land"]) if R["t_course"] is not None and R["t_land"] is not None else (et[0], et[-1])
        want = [a_ + f * (b_ - a_) for f in (0.25, 0.5, 0.75)]
        fr = cf.frame.to_numpy(int)
        ft = np.array([frame_t[int(f)] for f in fr])
        still_set = {int(fr[int(np.argmin(np.abs(ft - t)))]) for t in want}
    elif stills in ("", "none"):
        still_set = set()
    else:
        still_set = {int(x) for x in stills.split(",") if x.strip()}

    rows_by_frame = {f: g for f, g in mg[mg.frame >= 0].groupby("frame")}
    chk = []
    cap = cv2.VideoCapture(os.path.join(d, "camera.mkv"))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30",
                           "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                           "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    i = 0
    cum = dict(net=0, net_acc=0, gsc=0, gsc_acc=0)
    written = []
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and i >= max_frames):
            break
        img = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        t = frame_t.get(i)
        st = est_at(t) if t is not None and et[0] <= t <= et[-1] else None
        up_c = cam.B.T @ -(st["R"].T @ np.array([0.0, 0.0, 1.0])) if st is not None else cam.B.T @ np.array([0.0, 0.0, -1.0])
        if st is not None:
            for lab, (C, ax) in openings.items():
                c = cam.to_cam(st["R"].T @ (C - st["p"]))
                if c[2] < 0.5 or np.linalg.norm(c) > 40:
                    continue
                inner, _ = cam.squares(c, cam.B.T @ (st["R"].T @ ax), up_c)
                if inner is not None:
                    poly(img, inner, GREY, 1)
                    tag(img, inner.min(axis=0) + np.array([0, -2]), lab, GREY, 0.3)
        n_net = n_net_acc = n_gsc = n_gsc_acc = 0
        grp = rows_by_frame.get(i)
        for r in (grp.itertuples() if grp is not None else ()):
            gsc = str(r.method).startswith("amodal")
            acc = bool(r.accepted)
            status = str(r.status)
            gate = "" if pd.isna(r.gate) else str(r.gate)
            c = cam.to_cam(pos_body(float(r.range_m), float(r.az_deg), float(r.el_deg)))
            ctr = cam.project_cam(c[None, :])[0] if c[2] > 0.05 else np.array([np.nan, np.nan])
            inside = c[2] > 0.05 and -5 <= ctr[0] <= W + 5 and -5 <= ctr[1] <= H + 5
            if gsc:
                n_gsc += 1
                n_gsc_acc += acc
                col = ORANGE if acc else RED
                kk = re.search(r"\+k(\d)", str(r.method))
                txt = f"G{kk.group(1) if kk else ''} {gate} {r.range_m:.1f}m" + ("" if acc else f" {status}")
                if inside:
                    x, y = int(round(ctr[0])), int(round(ctr[1]))
                    rad = max(3, int(round(cam.f640 * (INNER_M / 2) / max(c[2], 0.3))))
                    cv2.circle(img, (x, y), min(rad, 400), col, 2 if acc else 1, cv2.LINE_AA)
                    cv2.circle(img, (x, y), 2, col, -1, cv2.LINE_AA)
                    tag(img, ctr + np.array([4, 12]), txt, col)
                else:
                    edge_marker(img, off_picture_point(cam, c), col, txt)
                continue
            n_net += 1
            n_net_acc += acc
            bearing = bool(r.bearing) or status == "bearing"
            if not inside:
                edge_marker(img, off_picture_point(cam, c), VIOLET if (acc and bearing) else GREEN if acc else RED,
                            f"{gate} {'brg' if bearing else f'{r.range_m:.1f}m'}" + ("" if acc else f" {status}"))
                continue
            if acc and bearing:
                cv2.drawMarker(img, (int(round(ctr[0])), int(round(ctr[1]))), VIOLET, cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)
                tag(img, ctr + np.array([6, -6]), f"{gate} brg", VIOLET)
                continue
            col = GREEN if acc else RED
            nv = np.array([r.nx, r.ny, r.nz], float)
            n_c = cam.B.T @ nv if np.isfinite(nv).all() and np.linalg.norm(nv) > 0.5 else -c / np.linalg.norm(c)
            if n_c @ c > 0:
                n_c = -n_c
            if c[2] > 0.3:
                inner, outer = cam.squares(c, n_c, up_c)
                poly(img, outer, col, 1)
                poly(img, inner, col, 2 if acc else 1)
                tag(img, (inner.min(axis=0) if inner is not None else ctr) + np.array([0, -4]),
                    f"{gate} {r.range_m:.1f}m" + ("" if acc else f" {status}"), col)
                if acc and st is not None and gate in openings:
                    C, _ = openings[gate]
                    cm = cam.to_cam(st["R"].T @ (C - st["p"]))
                    if cm[2] > 0.5:
                        chk.append(float(np.linalg.norm(cam.project_cam(cm[None, :])[0] - ctr)))
        for k, v in (("net", n_net), ("net_acc", n_net_acc), ("gsc", n_gsc), ("gsc_acc", n_gsc_acc)):
            cum[k] += v

        band = img.copy()
        cv2.rectangle(band, (0, 0), (W, 15), (0, 0, 0), -1)
        cv2.rectangle(band, (0, H - 14), (W, H), (0, 0, 0), -1)
        img = cv2.addWeighted(band, 0.6, img, 0.4, 0)
        if t is not None:
            j = int(np.searchsorted(pht, t, side="right")) - 1
            phase = phn[j] if j >= 0 else "-"
            tt = f"t-{t0_name} {t - t0:+6.2f} s" if t0 is not None else f"t {t:.2f}"
            spd = f"est {np.linalg.norm(st['v']):4.1f} m/s  sig {st['sig']:.2f} m" if st is not None else ""
        else:
            phase, tt, spd = "-", "no camera_frame record", ""
        tag(img, (4, 11), f"{label}  {phase:<9} {tt}  frame {i}  {spd}", WHITE, 0.36, clamp=False)
        tag(img, (4, H - 4), f"this frame: net {n_net_acc}/{n_net}  GSC {n_gsc_acc}/{n_gsc} accepted", WHITE, 0.33, clamp=False)
        x0 = 268
        for col, txt in ((GREEN, "net ranged"), (VIOLET, "net bearing"), (ORANGE, "GSC"), (RED, "rejected"), (GREY, "map via est")):
            cv2.rectangle(img, (x0, H - 11), (x0 + 8, H - 4), col, -1)
            tag(img, (x0 + 11, H - 4), txt, col, 0.3, clamp=False)
            x0 += 16 + int(len(txt) * 5.6)
        ff.stdin.write(img.tobytes())
        if i in still_set:
            p = os.path.join(out_dir, f"{base}_f{i:05d}.png")
            cv2.imwrite(p, img)
            written.append(p)
        i += 1
    ff.stdin.close()
    rc = ff.wait()
    cap.release()
    print(f"[{label}] {i} frames -> {out} (ffmpeg exit {rc}); drawn: net {cum['net_acc']}/{cum['net']} accepted, "
          f"GSC {cum['gsc_acc']}/{cum['gsc']} accepted")
    if chk:
        chk = np.array(chk)
        print(f"[{label}] self-check: accepted ranged net rows against their map gate seen from the estimate, centre distance "
              f"at 640 px: median {np.median(chk):.1f}, p90 {np.percentile(chk, 90):.1f}, n {len(chk)}")
    for p in written:
        print(f"[{label}] still {p}")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories, DRONE/NNNN or DRONE/latest[:N]")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--flightlogs", default=None, help="the pulled runs' root (else local.yaml's flightlogs:, else sync-drone's default)")
    ap.add_argument("--stills", default="auto", help="auto (COURSE at 25 / 50 / 75 %%), none, or a comma list of file frames")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after this many pictures (a quick look)")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("flight_detections: ffmpeg is not on the PATH")
    os.makedirs(a.out_dir, exist_ok=True)
    rc = 0
    for run in flight_run.find_all(a.runs, a.flightlogs):
        rc |= render(run, a.out_dir, a.stills, a.max_frames)
    return 1 if rc else 0


if __name__ == "__main__":
    sys.exit(main())
