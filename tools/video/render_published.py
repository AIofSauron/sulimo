#!/usr/bin/env python3
"""render_published.py: two-panel 360p comparison, left V3, right ML + out-of-frame fallback, for (a) a REAL log replayed offline and
(b) a closed-loop SIM flight that ML drove. Kind is picked by the folder: camera.mkv = real replay, tap.mkv + aux.jsonl = sim flight.

Drawing rules (Neel, 2026-10-22/24):
  * the picture is the 960 x 540 tap. Outline green = ranged fix, purple = bearing only. Dots white; on the ML panel YELLOW = ML corner V3
    missed (any corner of any V3 sighting on the picture, max(6 px, 8 % of the ML gate's side)). No arrows, no true-corner marks.
  * THE FALLBACK has two sources, drawn as the gate's inner + outer edges, only on pictures where a fallback fix was published, from the
    pose the estimate USED, each with a small tag beside it:
      dotted light blue (BGR 255,200,120)  "head"  = the close-range pose head's published pose (head_t, head_R reprojected through the
                                                        lens; the regressed 8 corners are NOT what those rows publish)
      dotted pink       (BGR 255,80,255)   "run11"  = run11's published corners (straight edges, a quad with a corner behind the camera skipped)
    No other element uses blue or pink (the bearing-only outline is violet). Selection (flight_client/gate_net.py): _aux runs only when the main net published no ranged
    sighting (LearnedStage.observe, :1183-1185); with DET_NET_AUX_HEAD_FIRST (true in ml.yaml / sim_ml.yaml since d50a1b0) the head's pick
    (aux_head_pick, :888) goes first and run11's pose pick (aux_pose_pick, :861) only when the head has no offer (_aux, :1224-1230); with it
    false the other way round. Logs written from 2026-10-24 also carry the published pose itself (aux.jsonl pub_src / pub_t / pub_R /
    pub_uv8_proj; aux_published.npz pub_src / pub_t / pub_R): ML_POSE_ESTIMATION.md. (Copied from handoff_scripts/video, this note updated.)
  * the dark margin around the picture: per side the 95th percentile of the out-of-frame extent of the traces reaching outside on that side,
    plus 8 px, capped at 20 % of the picture; anything beyond is clipped. HARD 360p cap.
  * sim: sightings the map rejected are not drawn (rung.npz mapgate). Real replay: no map, so nothing is filtered as rejected.
  * Head rows are checked: real = rigid camera->body fit of head_t against the published position (<5 mm or stop); sim = head_t recomputed by
    re-running pv5 on CPU against the logged head_t (<10 mm or stop; head_R is not logged, so it comes from that re-run).

Real:  render_published.py RUN OUT.mp4 --v3 V3.parquet --ml ML.parquet --aux-npz ML.aux_published.npz --tree CHECKOUT
           [--drone D | --calibration CAL.json]   (default: the log's own camera, RUN = Logs/<drone>/<NNNN>_auto; camera.for_log)
Sim:   render_published.py FLIGHT OUT.mp4 --v3 V3.parquet --tree SIM_TREE --amodal-dir CHECKOUT/tools/amodal_corners
           --head-weights pv5.pt [--pose-cache P.pkl]       (SIM_TREE supplies tools/sim_racing; run it in the ROS shell)
Common: [--t0 S --t1 S] (real: t_cap_s; sim: s from the course start) [--fps 30] [--title "L1|L2|.."] [--run-label ".."]
        [--stills T1,T2 --stills-prefix P] (PNGs instead of a video; times ascending) [--stats] (print the fallback source counts)
"""
import argparse
import json
import math
import os
import pickle
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--v3", required=True)
ap.add_argument("--ml")
ap.add_argument("--aux-npz")
ap.add_argument("--tree", required=True)
ap.add_argument("--amodal-dir", default=None)
ap.add_argument("--head-weights", default=os.path.expanduser("~/close9t/amodal_pose_head_pv5.pt"))
ap.add_argument("--pose-cache", default=None)
ap.add_argument("--t0", type=float, default=None)
ap.add_argument("--t1", type=float, default=None)
ap.add_argument("--fps", type=float, default=30.0)
ap.add_argument("--title", default="")
ap.add_argument("--title-s", type=float, default=7.0)
ap.add_argument("--run-label", default="")
ap.add_argument("--v3-title", default=None)
ap.add_argument("--ml-title", default=None)
ap.add_argument("--stills", default="")
ap.add_argument("--stills-prefix", default="still")
ap.add_argument("--still-keys", default="", help="comma list of picture keys (real: frame_id; sim: tap index), instead of --stills times")
ap.add_argument("--stats", action="store_true")
ap.add_argument("--margin-cap", type=float, default=0.20)
ap.add_argument("--pct", type=float, default=95.0)
ap.add_argument("--drone", default=None, help="real: the drone whose camera took the log (default: RUN's parent folder)")
ap.add_argument("--calibration", default=None, help="real: draw through this calibrate_camera.py JSON instead of the log's own")
a = ap.parse_args()
a.run, a.v3 = os.path.abspath(a.run), os.path.abspath(a.v3)
SIM = os.path.exists(os.path.join(a.run, "tap.mkv")) and os.path.exists(os.path.join(a.run, "aux.jsonl"))
# camera.py and pose.py (the amodal net's lens model and gate model) are beside this file, on the script's own path. The sim kind
# also needs tools/sim_racing (milestone_video, corner_compare) and tools/amodal_corners (model, evaluate, pose_head) of a tree at
# the tag archive/pq2-full-research (--tree, --amodal-dir).
amd = a.amodal_dir or os.path.join(a.tree, "tools", "amodal_corners")
sys.path.insert(0, os.path.join(a.tree, "tools", "sim_racing"))
sys.path.insert(1, amd)
import camera as cam_mod                           # noqa: E402  GateCamera (the net's lens model, 640 x 360)
import pose as pose_mod                            # noqa: E402  MODEL (inner TL TR BR BL, outer TL TR BR BL)

TW, TH = 960, 540
OUT_H = 360
BG, PANEL, INK, INK2 = (28, 24, 21), (38, 33, 29), (245, 243, 241), (196, 186, 180)       # BGR
FONT_DIR = "/usr/share/fonts/truetype/dejavu"


def font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


def put_texts(img, texts):
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(pil)
    for t in texts:
        s, (x, y), f, col = t[:4]
        if len(t) > 4 and t[4] == "chip":
            l, tp, r, b = dr.textbbox((x, y), s, font=f)
            dr.rectangle((l - 6, tp - 4, r + 6, b + 4), fill=(0, 0, 0))
        dr.text((x, y), s, font=f, fill=col)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


PLAIN, MISSED = (245, 243, 241), (0, 235, 255)
BLUE, PINK = (255, 200, 120), (255, 80, 255)               # BGR: head pose / run11 corners; used for nothing else
SRC_COL = {"head": BLUE, "run11": PINK}
OUTLINE = {"accepted": (80, 220, 60), "bearing": (200, 60, 160)}
DOT_STEP = 16
ML = MR_ = MT = MB = 0
CW, CH = TW, TH
# the head pose is drawn through the camera that took the picture: sim = the training camera (gollum's, the render's), real = the
# log's own calibration (camera.for_log: RUN's drone and run number, as the board's aux_heads solves with it)
if SIM:
    cam = cam_mod.GateCamera.load()
else:
    cam, _cam_src = cam_mod.for_log(run_dir=a.run, drone=a.drone, calibration=a.calibration)
    print("render_published: camera", _cam_src, flush=True)


def rgb(c):
    return (c[2], c[1], c[0])


def set_margins(m):
    global ML, MR_, MT, MB, CW, CH
    ML, MR_, MT, MB = (int(math.ceil(v)) for v in m)
    CW, CH = TW + ML + MR_, TH + MT + MB


# ------------------------------------------------------------------------------------------- shared ----
def sighting(uv8, c4, cls):
    quads, pts = [], np.zeros((0, 2))
    if uv8 is not None:
        uv = np.asarray(uv8, float).reshape(8, 2)
        quads = [q for q in (uv[:4], uv[4:]) if np.isfinite(q).all()]
        pts = uv[np.isfinite(uv).all(1)]
    if not quads and c4 is not None:
        q = np.asarray(c4, float).reshape(4, 2)
        if np.isfinite(q).all():
            quads, pts = [q], q
    return dict(cls=cls, quads=quads, pts=pts)


def side_len(s):
    return max([float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).mean()) for q in s["quads"]] or [0.0])


def edge_polys(t, R):
    """The gate's 8 edges (inner 4, outer 4) of the pose (t, R) in the camera frame, each a dense polyline in tap px (NaN = not projectable)."""
    xc = pose_mod.MODEL @ np.asarray(R, float).T + np.asarray(t, float)[None]
    sg = np.linspace(0, 1, 400)[:, None]
    polys = []
    for a_, b_ in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4)]:
        uv, ok = cam.project(xc[a_][None] * (1 - sg) + xc[b_][None] * sg)
        uv = (np.asarray(uv, float) + 0.5) * 1.5 - 0.5             # the 640 x 360 picture -> the 960 x 540 tap
        uv[~np.asarray(ok, bool) | ~np.isfinite(uv).all(1) | (np.abs(uv) > 2e4).any(1)] = np.nan
        polys.append(uv)
    return polys


def corner_polys(uv8, flag):
    uv = np.asarray(uv8, float).reshape(8, 2)
    flag = np.asarray(flag, int)
    return [np.vstack([uv[s], uv[s][:1]]) for s in (slice(0, 4), slice(4, 8)) if np.isfinite(uv[s]).all() and not (flag[s] == 3).any()]


def offers(dets, rel_max, pose_max_range, head_cap, sig_max, sig_big, sig_rel, head_min_score, run_min_score=0.5):
    """(run11 offers, head offers) for one picture's detections, the conditions of gate_net.aux_pose_pick :858 and aux_head_pick :885.
    dets: dicts with score and optional t, rel_sigma, head_t, head_sig."""
    r11 = hd = False
    for d in dets:
        t = d.get("t")
        if t is not None and np.all(np.isfinite(t)) and t[2] > 0 and d.get("rel_sigma") is not None and np.isfinite(d["rel_sigma"]) \
                and d["rel_sigma"] <= rel_max and d["score"] >= run_min_score and np.linalg.norm(t) <= pose_max_range:
            r11 = True
        ht, sg = d.get("head_t"), d.get("head_sig")
        if ht is not None and sg is not None and np.all(np.isfinite(ht)) and np.all(np.isfinite(sg)):
            r, s = float(np.linalg.norm(ht)), np.sort(np.asarray(sg, float))
            if d["score"] >= head_min_score and r <= head_cap and s[1] <= max(sig_max, sig_rel * r) and s[2] <= sig_big:
                hd = True
    return r11, hd


# ------------------------------------------------------------------------------------------ sources ----
class Real:
    """a real log replayed offline (v1pv2_frames outputs for the same frames)"""
    v3_title, ml_title = "V3 (replayed offline)", "ML + out-of-frame fallback (replayed offline)"

    def __init__(self):
        self.ml_df = pd.read_parquet(a.ml)
        v3_df = pd.read_parquet(a.v3)
        fr = pd.read_parquet(a.ml.replace(".parquet", ".frames.parquet"))[["frame_id", "t_cap_s"]].sort_values("frame_id")
        self.z = dict(np.load(a.aux_npz, allow_pickle=True))
        self.v3 = self._rows(v3_df, False)
        self.ml = self._rows(self.ml_df, True)
        self.fb = self._fallback()
        self.keys, self.times = fr.frame_id.values.astype(int), fr.t_cap_s.values.astype(float)
        self.path = os.path.join(a.run, "camera.mkv")
        am = self.ml_df[self.ml_df.published & ~self.ml_df.method.astype(str).str.contains("amodal")]
        self.ranged = set(am[am.range_trusted.astype(bool)].frame_id.astype(int))        # pictures where the fallback is not asked

    @staticmethod
    def _rows(df, ml):
        out = {}
        for r in df[df.published].sort_values(["frame_id", "out_rank"]).itertuples():
            if ml and "+amodal+" in str(r.method):
                continue
            uv8, c4 = np.asarray(r.uv8_tap, float), np.asarray(r.corners4, float) / 2.0
            has8 = np.isfinite(uv8).any()
            if not has8 and not np.isfinite(c4).all():
                continue
            out.setdefault(int(r.frame_id), []).append(sighting(uv8 if has8 else None, None if has8 else c4, "accepted" if bool(r.range_trusted) else "bearing"))
        return out

    def _fallback(self):
        z = self.z
        byf = {}
        for i, f in enumerate(z["frame_id"]):
            byf.setdefault(int(f), []).append(i)
        self.byf = byf
        am = self.ml_df[self.ml_df.published & self.ml_df.method.astype(str).str.contains("amodal")]
        out, P, T = {}, [], []
        for r in am.itertuples():
            head = str(r.method).endswith("+head")
            uv = np.asarray(r.uv8_tap, float).reshape(8, 2)
            best = None
            for i in byf.get(int(r.frame_id), []):
                ok = np.isfinite(z["head_t"][i]).all() if head else np.isfinite(z["t_cam"][i]).all()
                d = float(np.nanmax(np.abs(z["corners_tap"][i] - uv)))
                if ok and (best is None or d < best[0]):
                    best = (d, i)
            if best is None or best[0] > 0.05:
                raise SystemExit(f"no aux row for published fallback row frame {r.frame_id} {r.method} (best {best})")
            i = best[1]
            if head:
                polys = edge_polys(z["head_t"][i], z["head_R"][i])
                P.append([r.px, r.py, r.pz]); T.append(z["head_t"][i])
            else:
                polys = corner_polys(uv, z["flag"][i])
            out.setdefault(int(r.frame_id), []).append(dict(kind="head" if head else "run11", polys=polys))
        if len(T) >= 4:                                              # camera frame -> body frame is rigid: fit it, then compare
            P, T = np.array(P), np.array(T)
            A = np.c_[T, np.ones(len(T))]
            sol = np.linalg.lstsq(A, P, rcond=None)[0]
            e = np.linalg.norm(A @ sol - P, axis=1)
            print(f"real fallback rows: {len(T)} pose-head; head_t vs the published position, rigid cam->body fit: residual max {e.max() * 1000:.2f} mm")
            if e.max() > 0.005:
                raise SystemExit("head_t does not reproduce the published position: not drawing it")
        return out

    def offers_at(self, k):
        z = self.z
        dets = [dict(score=z["score"][i], t=z["t_cam"][i], rel_sigma=z["rel_sigma"][i], head_t=z["head_t"][i], head_sig=z["head_sig"][i])
                for i in self.byf.get(int(k), [])]
        return offers(dets, 0.06, 6.0, 4.8, 0.15, 1.0, 0.06, 0.7)

    def asked(self, k):
        return int(k) not in self.ranged

    def frame(self, k, t):
        return self.v3.get(int(k), []), self.ml.get(int(k), []), self.fb.get(int(k), []), (a.run_label + "   " if a.run_label else "") + f"t {t:.2f} s"

    def timeline(self):
        lo = a.t0 if a.t0 is not None else float(self.times.min())
        hi = a.t1 if a.t1 is not None else float(self.times.max())
        m = (self.times >= lo) & (self.times <= hi)
        return [(int(k), float(t), int(k)) for k, t in zip(self.keys[m], self.times[m])], lo, hi


class Sim:
    """a closed-loop simulated flight: tap.mkv + aux.jsonl (the live node's sightings) + the run's rung.npz; V3 = v1pv2_frames on its tap"""
    v3_title, ml_title = "V3 (open loop on the same pictures)", "ML + out-of-frame fallback (drove this flight)"

    def __init__(self):
        import milestone_video as mv
        import corner_compare as cc
        fd = a.run
        self.run = mv._flight_run(fd)
        taps = mv.read_tap_index(os.path.join(fd, "tap"))
        self.tap_t = np.array([t["t"] for t in taps])
        self.cam_dt = float(json.load(open(os.path.join(fd, "bundle.json")))["vision"]["cam_dt_s"])
        self.d = np.load(os.path.join(self.run, "rung.npz"), allow_pickle=True)
        s = json.load(open(os.path.join(fd, "report", "summary.json")))
        self.t0 = float(s["course_t0"])
        self.cross_t = sorted(self.t0 + float(g["t"]) for g in s["gates"] if g.get("status") == "through" and "t" in g)
        self.t_stop = cc.course_window(fd)[1]
        self.cap_t = self.tap_t + self.cam_dt
        d = self.d
        self.mt, self.mr_, self.macc, self.mbear, self.mmeth = d["mapgate_t_cap"], d["mapgate_range_m"], d["mapgate_accepted"] > 0.5, d["mapgate_bearing"] > 0.5, d["mapgate_method"]
        rows = [json.loads(x) for x in open(os.path.join(fd, "aux.jsonl"))]
        self.by_k = {}
        for r in rows:
            if r["t_cap"] is None:
                continue
            k = int(np.argmin(np.abs(self.cap_t - r["t_cap"])))
            if abs(self.cap_t[k] - r["t_cap"]) < 0.004:
                self.by_k[k] = r
        v3df = pd.read_parquet(a.v3)
        v3df = v3df[v3df.published]
        self.v3 = {}
        for r in v3df.itertuples():
            uv8, c4 = np.asarray(r.uv8_tap, float), np.asarray(r.corners4, float) / 2.0
            has8 = np.isfinite(uv8).any()
            if not has8 and not np.isfinite(c4).all():
                continue
            self.v3.setdefault(int(r.frame_id), []).append(sighting(uv8 if has8 else None, None if has8 else c4, "accepted" if bool(r.range_trusted) else "bearing"))
        tr, est = d["truth"], d["est"]
        pt = np.stack([np.interp(est[:, 0], tr[:, 0], tr[:, 1 + i]) for i in range(3)], 1)
        self.err_t, self.err = est[:, 0], np.linalg.norm(est[:, 1:4] - pt, axis=1)
        self.poses = self._head_poses()
        self.ml, self.fb = {}, {}
        for k, r in self.by_k.items():
            self.ml[k], self.fb[k] = self._ml_frame(r)

    def _cls(self, t_cap, p):
        i = np.flatnonzero(np.abs(self.mt - t_cap) < 1e-4)
        am = "amodal" in p["method"]
        i = [j for j in i if ("amodal" in str(self.mmeth[j])) == am] or list(i)
        if not len(i):
            return "unoffered"
        rr = p["range_m"] if np.isfinite(p["range_m"]) else 0.0
        j = min(i, key=lambda j: abs((self.mr_[j] if np.isfinite(self.mr_[j]) else 0.0) - rr))
        if not self.macc[j]:
            return "rejected"
        return "bearing" if self.mbear[j] else "accepted"

    def _used(self):
        """(t_cap, aux index) of every fallback trace drawn: an amodal published sighting the map did not reject -> each aux_used detection"""
        for k, r in self.by_k.items():
            if any("amodal" in p["method"] and self._cls(r["t_cap"], p) != "rejected" for p in r["pub"]):
                for ix in sorted(set(r["aux_used"])):
                    yield k, r, ix

    def _head_poses(self):
        """(t_cap, ix) -> (t, R) of the pose head for each pv5 trace drawn, by re-running pv5 on the tap picture (CPU)."""
        need = [(k, r, ix) for k, r, ix in self._used() if "head_t" in r["aux"][ix] and "t" not in r["aux"][ix]]
        cache = {}
        if a.pose_cache and os.path.exists(a.pose_cache):
            cache = pickle.load(open(a.pose_cache, "rb"))
        todo = [x for x in need if (round(float(x[1]["t_cap"]), 6), x[2]) not in cache]
        if todo:
            import csv
            import torch
            import model as mdl
            import evaluate as ev
            import pose_head
            torch.set_num_threads(16)
            net = mdl.AmodalGateNet(pretrained=None).eval()
            net.load_state_dict(torch.load(a.head_weights, map_location="cpu"))
            rows = list(csv.DictReader(open(os.path.join(a.run, "tap.csv"))))
            tidx = {int(round(float(int(x["t_ns"]) * 1e-9 + self.cam_dt) * 1e6)): int(x["index"]) for x in rows}
            capi = np.array([int(x["t_ns"]) * 1e-9 + self.cam_dt for x in rows]); idx = np.array([int(x["index"]) for x in rows])
            want = {}
            for k, r, ix in todo:
                j = int(np.argmin(np.abs(capi - r["t_cap"])))
                want.setdefault(int(idx[j]), []).append((r, ix))
            vc = cv2.VideoCapture(os.path.join(a.run, "tap.mkv"))
            fi, last = -1, max(want)
            while fi < last:
                ok, img = vc.read()
                fi += 1
                if not ok:
                    break
                if fi not in want:
                    continue
                dl = ev.run_amodal(net, [cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)], __import__("torch").device("cpu"), score_thr=0.25)[0]
                for r, ix in want[fi]:
                    g = r["aux"][ix]
                    uv = (np.asarray(g["uv8"], float) + 0.5) * (640.0 / float(r["w"])) - 0.5
                    e = [float(np.nanmedian(np.linalg.norm(np.asarray(x["corners"]) - uv, axis=1))) for x in dl]
                    d = dl[int(np.argmin(e))]
                    ph = d["pose_head"]
                    t = np.asarray(ph["t"], float).reshape(3)
                    cache[(round(float(r["t_cap"]), 6), ix)] = (t, pose_head.rotation_from(ph["a"], ph["u"], t), float(np.linalg.norm(t - np.asarray(g["head_t"], float))))
            if a.pose_cache:
                pickle.dump(cache, open(a.pose_cache, "wb"))
        worst = max([cache[(round(float(r["t_cap"]), 6), ix)][2] for k, r, ix in need] or [0.0])
        print(f"sim pose-head traces: {len(need)}; recomputed head_t vs the logged head_t: max {worst * 1000:.1f} mm")
        if worst > 0.010:
            raise SystemExit("recomputed head_t does not match the logged head_t: not drawing it")
        return {key: v for key, v in cache.items()}

    def _ml_frame(self, r):
        s = TW / float(r["w"])
        sights, fb = [], []
        for p in r["pub"]:
            c = self._cls(r["t_cap"], p)
            if "amodal" in p["method"]:
                if c == "rejected":
                    continue
                for ix in r["aux_used"]:
                    g = r["aux"][ix]
                    if "head_t" in g and "t" not in g:
                        t, R, _ = self.poses[(round(float(r["t_cap"]), 6), ix)]
                        fb.append(dict(kind="head", polys=edge_polys(t, R)))
                    else:
                        fb.append(dict(kind="run11", polys=corner_polys((np.asarray(g["uv8"], float) + 0.5) * s - 0.5, g["flag"])))
                continue
            if p["uv8"] is None or c == "rejected":
                continue
            uv = np.asarray(p["uv8"], float)
            uv[uv < -1e8] = np.nan
            sights.append(sighting((uv + 0.5) * s - 0.5, None, c))
        seen, fb2 = set(), []
        for g in fb:
            key = (g["kind"],) + tuple(np.round(np.nan_to_num(np.concatenate([q[::50] for q in g["polys"]])).ravel(), 1)) if g["polys"] else None
            if key is not None and key not in seen:
                seen.add(key)
                fb2.append(g)
        return sights, fb2

    def offers_at(self, k):
        r = self.by_k.get(k)
        if r is None:
            return False, False
        dets = [dict(score=g["score"], t=g.get("t"), rel_sigma=g.get("rel_sigma"), head_t=g.get("head_t"), head_sig=g.get("head_sig")) for g in r["aux"]]
        return offers(dets, 0.06, 6.0, 6.0, 0.15, 1.0, 0.06, 0.7)

    def asked(self, k):
        r = self.by_k.get(k)
        return bool(r and r.get("asked"))

    def frame(self, k, t):
        e = float(np.interp(t, self.err_t, self.err))
        n = int(np.searchsorted(self.cross_t, t, side="right"))
        return self.v3.get(int(k), []), self.ml.get(int(k), []), self.fb.get(int(k), []), f"t {t - self.t0:+.2f} s   pos err {e:.2f} m   gates {n}"

    def timeline(self):
        lo = a.t0 if a.t0 is not None else -1.5
        hi = a.t1 if a.t1 is not None else self.t_stop - self.t0 + 2.0
        out = []
        for t in np.arange(self.t0 + lo, self.t0 + hi, 1.0 / a.fps):
            k = max(int(np.searchsorted(self.tap_t + self.cam_dt, t, side="right")) - 1, 0)
            out.append((k, float(t), k))
        return out, lo, hi


src = Sim() if SIM else Real()
v3_title, ml_title = a.v3_title or src.v3_title, a.ml_title or src.ml_title

# ------------------------------------------------------------------------------------------ drawing ----


def fb_extent(polys):
    e = np.zeros(4)
    for Pl in polys:
        Pl = Pl[np.isfinite(Pl).all(1)]
        if len(Pl):
            e = np.maximum(e, [-Pl[:, 0].min(), Pl[:, 0].max() - TW, -Pl[:, 1].min(), Pl[:, 1].max() - TH])
    return np.maximum(e, 0.0)


def margins_for(traces):
    E = np.array([fb_extent(t) for t in traces]).reshape(-1, 4)
    m, p95, cnt = np.zeros(4), np.zeros(4), np.zeros(4, int)
    caps = np.array([TW, TW, TH, TH]) * a.margin_cap
    for i in range(4):
        v = E[:, i][E[:, i] > 0]
        cnt[i] = len(v)
        if len(v):
            p95[i] = np.percentile(v, a.pct)
            m[i] = min(p95[i] + 8.0, caps[i])
    return m, p95, cnt


def poly_line(img, q, col, thick):
    p = np.round(np.asarray(q, float) + [ML, MT])
    if not np.isfinite(p).all() or np.abs(p).max() > 1e5:
        return
    p = p.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [p], True, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.polylines(img, [p], True, col, thick, cv2.LINE_AA)


def dot(img, q, col):
    c = (int(round(q[0] + ML)), int(round(q[1] + MT)))
    if 0 <= c[0] < CW and 0 <= c[1] < CH:
        cv2.circle(img, c, 8, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, c, 6, col, -1, cv2.LINE_AA)


def dotted(img, Pl, col):
    p = np.asarray(Pl, float) + [ML, MT]
    carry = 0.0
    for i in range(len(p) - 1):
        s, e = p[i], p[i + 1]
        if not (np.isfinite(s).all() and np.isfinite(e).all()):
            continue
        L = float(np.hypot(*(e - s)))
        if L > 400:
            continue
        t = DOT_STEP - carry if carry > 0 else 0.0
        while t <= L + 1e-6:
            c = s + (e - s) * (t / L if L > 0 else 0)
            x, y = int(round(c[0])), int(round(c[1]))
            if 0 <= x < CW and 0 <= y < CH:
                cv2.circle(img, (x, y), 7, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 5, col, -1, cv2.LINE_AA)
            t += DOT_STEP
        carry = L - (t - DOT_STEP)


def tag_anchor(g):
    """where the source tag goes: a DRAWN dot of the trace (on a segment that is dotted, inside the canvas, clear of its edge) nearest the picture's centre"""
    pts = []
    for Pl in g["polys"]:
        p = np.asarray(Pl, float) + [ML, MT]
        for i in range(len(p) - 1):
            s_, e_ = p[i], p[i + 1]
            if not (np.isfinite(s_).all() and np.isfinite(e_).all()):
                continue
            L = float(np.hypot(*(e_ - s_)))
            if L > 400:
                continue
            for t in np.arange(0.0, L + 1e-6, DOT_STEP):
                pts.append(s_ + (e_ - s_) * (t / L if L > 0 else 0))
    pts = np.array(pts).reshape(-1, 2)
    pts = pts[(pts[:, 0] > 24) & (pts[:, 0] < CW - 110) & (pts[:, 1] > 90) & (pts[:, 1] < CH - 110)]
    if not len(pts):
        return None
    c = np.array([ML + TW / 2.0, MT + TH / 2.0])
    return pts[int(np.argmin(np.hypot(*(pts - c).T)))]


def panel(im, sights, fb=None, flags=None):
    img = np.full((CH, CW, 3), PANEL, np.uint8)
    if im is not None:
        img[MT:MT + TH, ML:ML + TW] = im
    for s in sorted(sights, key=lambda s: s["cls"] != "bearing"):
        for n, q in enumerate(s["quads"]):
            poly_line(img, q, OUTLINE[s["cls"]], 3 if n == 0 else 2)
    for i, s in enumerate(sights):
        for k, q in enumerate(s["pts"]):
            dot(img, q, MISSED if flags is not None and not flags[i][k] else PLAIN)
    for g in fb or []:
        for Pl in g["polys"]:
            dotted(img, Pl, SRC_COL[g["kind"]])
    return img


def match_flags(ml, v3):
    allv3 = [s["pts"] for s in v3 if len(s["pts"])]
    allv3 = np.concatenate(allv3) if allv3 else np.zeros((0, 2))
    out = []
    for s in ml:
        if len(allv3) == 0 or len(s["pts"]) == 0:
            out.append(np.zeros(len(s["pts"]), bool))
            continue
        tol = max(6.0, 0.08 * side_len(s))
        out.append(np.hypot(s["pts"][:, None, 0] - allv3[None, :, 0], s["pts"][:, None, 1] - allv3[None, :, 1]).min(1) <= tol)
    return out


def out_w():
    w = int(round((2 * CW + 4) * OUT_H / CH))
    return w + (w & 1)


def compose(k, t, im):
    v3, ml, fb, note = src.frame(k, t)
    img = np.concatenate([panel(im, v3), np.full((CH, 4, 3), BG, np.uint8), panel(im, ml, fb, match_flags(ml, v3))], 1)
    f, fs, ft = font(36, True), font(30), font(30, True)
    texts = [(v3_title, (14, 16), f, rgb(INK), "chip"), (ml_title, (CW + 4 + 14, 16), f, rgb(INK), "chip"),
             ("outline: green = ranged fix, purple = bearing only", (14, CH - 52), fs, rgb(INK2), "chip"),
             ("yellow = V3 missed this corner", (CW + 4 + 14, CH - 52), fs, rgb(INK2), "chip"),
             ("dotted blue = close-range pose head, dotted pink = run11 out-of-frame corners", (CW + 4 + 14, CH - 96), fs, rgb(INK2), "chip"),
             (note, (14, 64), fs, rgb(INK2), "chip")]
    for g in fb:
        p = tag_anchor(g)
        if p is not None:
            texts.append((g["kind"], (int(p[0]) + CW + 4 + 12, int(p[1]) - 14), ft, rgb(SRC_COL[g["kind"]]), "chip"))
    img = put_texts(img, texts)
    return cv2.resize(img, (out_w(), OUT_H), interpolation=cv2.INTER_AREA)


class Reader:
    """the tap / camera video decoded in order, never seeked (a seek is off by one); get(k) for k not before the last."""

    def __init__(self, path):
        self.cap, self.k, self.img = cv2.VideoCapture(path), -1, None

    def get(self, k):
        while self.k < k:
            ok, im = self.cap.read()
            if not ok:
                break
            self.k += 1
            self.img = im
        im = self.img
        return im if im is None or im.shape[1] == TW else cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------------------------- run ----
tl, lo, hi = src.timeline()
reader = Reader(os.path.join(a.run, "tap.mkv" if SIM else "camera.mkv"))
keys = sorted({k for k, _, _ in tl})
traces = [g["polys"] for k in keys for g in src.fb.get(k, [])]
m, p95, cnt = margins_for(traces) if traces else (np.zeros(4), np.zeros(4), np.zeros(4, int))
set_margins(m)
n_h = sum(any(g["kind"] == "head" for g in src.fb.get(k, [])) for k in keys)
n_r = sum(any(g["kind"] == "run11" for g in src.fb.get(k, [])) for k in keys)
n_b = sum(1 for k in keys if src.asked(k) and all(src.offers_at(k)))
n_bh = sum(1 for k in keys if src.asked(k) and all(src.offers_at(k)) and any(g["kind"] == "head" for g in src.fb.get(k, [])))
n_br = sum(1 for k in keys if src.asked(k) and all(src.offers_at(k)) and any(g["kind"] == "run11" for g in src.fb.get(k, [])))
n_both_drawn = sum(1 for k in keys if {g["kind"] for g in src.fb.get(k, [])} == {"head", "run11"})
n_head_when_r11 = sum(1 for k in keys if any(g["kind"] == "head" for g in src.fb.get(k, [])) and src.offers_at(k)[0])
print(f"{'sim' if SIM else 'real'} clip {lo:.1f}-{hi:.1f}, {len(tl)} output pictures ({len(keys)} distinct); margin l/r/t/b tap px {[int(x) for x in m]} "
      f"(p95 uncapped {[int(x) for x in p95]}, traces reaching outside {list(cnt)}), canvas {CW}x{CH}, out {out_w()}x{OUT_H}")
print(f"STATS pictures with a published fallback: head {n_h}, run11 {n_r}; both drawn on one picture {n_both_drawn}; fallback asked and BOTH offered "
      f"{n_b} (published head {n_bh}, run11 {n_br}); head published although run11 offered {n_head_when_r11}")
print("example picture keys: head", [k for k in keys if any(g["kind"] == "head" for g in src.fb.get(k, []))][::max(n_h // 6, 1)][:6],
      "run11", [k for k in keys if any(g["kind"] == "run11" for g in src.fb.get(k, []))][::max(n_r // 6, 1)][:6])
if a.still_keys:
    tmap = {k: t for k, t, _ in tl}
    for k in sorted(int(x) for x in a.still_keys.split(",") if x.strip()):
        p = f"{a.stills_prefix}_k{k}.png"
        cv2.imwrite(p, compose(k, (src.tap_t[k] + src.cam_dt) if SIM else tmap[k], reader.get(k)))
        print("still", p, "V3", len(src.v3.get(k, [])), "ML", len(src.ml.get(k, [])), "fallback", [g["kind"] for g in src.fb.get(k, [])])
    sys.exit(0)
if a.stills:
    for ts in sorted(float(x) for x in a.stills.split(",") if x.strip()):
        j = int(np.argmin([abs(t - (ts if not SIM else src.t0 + ts)) for _, t, _ in tl]))
        k, t, _ = tl[j]
        p = f"{a.stills_prefix}_t{ts:.2f}_k{k}.png"
        cv2.imwrite(p, compose(k, t, reader.get(k)))
        print("still", p, "V3", len(src.v3.get(k, [])), "ML", len(src.ml.get(k, [])), "fallback", [g["kind"] for g in src.fb.get(k, [])])
    sys.exit(0)
w = out_w()
wr = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{OUT_H}", "-r", str(a.fps),
                       "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
                      stdin=subprocess.PIPE)
if a.title:
    card = np.full((OUT_H * 2, w * 2, 3), BG, np.uint8)
    texts, y = [], 60
    for i, s in enumerate(a.title.split("|")):
        texts.append((s, (80, y), font(52 if i == 0 else 34, i == 0), rgb(INK if i == 0 else INK2)))
        y += 100 if i == 0 else 62
    card = cv2.resize(put_texts(card, texts), (w, OUT_H), interpolation=cv2.INTER_AREA)
    for _ in range(int(a.fps * a.title_s)):
        wr.stdin.write(card.tobytes())
for k, t, _ in tl:
    wr.stdin.write(compose(k, t, reader.get(k)).tobytes())
wr.stdin.close()
wr.wait()
print("wrote", a.out)
