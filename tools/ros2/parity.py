#!/usr/bin/env python3
"""Sim against real, frame for frame: the same run's camera frames rendered in Gazebo at the poses
the board estimated (render_poses.py), both put through the flown V1pV2 detector
(tools/replay/v1pv2_frames.py, unchanged, joined to each one's replay map fusion), compared per
range bin of the gate.

    python3 tools/ros2/parity.py --real REAL.parquet --sim SIM.parquet --labels LABELS.parquet \\
        --real-video RUN/camera.mkv --sim-video SIMRUN/camera.mkv --out DIR

THE GATES IN A FRAME are the labels render_poses.py wrote: the map's openings projected through the
real camera at the board's estimated pose. For the sim frame that is its exact ground truth; for
the real frame it is the estimate's view of it (wrong by the estimate's error, 0.2-0.5 m: the
residual columns carry that). A candidate belongs to the gate whose projected outer square holds
its centre (the classical quad's centroid, else v2's corners', else its bbox centre); a candidate
in none is `no gate` (in the real frame: a sign, a person, a banner -- the false positives; in the
sim, the backdrop's). The bin is the gate's range (the labels' range_m_outer: camera to the
outer square's centre).

PER BIN, sim and real, over the frames both have:
  * gates in view: label rows with all four outer corners in the picture (v > 0), per frame;
  * detection rate: of those gate-frames, the share with a PUBLISHED sighting belonging to it --
    the bar: |sim - real| <= 5 pp;
  * published per frame: published sightings belonging to the bin's gates, per frame;
  * verdict mix: v2's candidates belonging to the bin, gate / uncertain / reject shares (5 pp);
  * corner residual: published classical quads (`corners4`, outer or inner by slot_set) against the
    gate's projected square, median px over the 4 corners (1920 px);
  * match rate: published and offered to the map (map_status not in not_fed / not_offered / ''),
    the share `matched` (5 pp).
`no gate` row: published per frame outside every gate.

IMAGE STATISTICS (every --img-step'th common frame):
  * ring chroma: per gate-frame (range <= 15 m, all outer corners in view) the median H, S, V of
    its bar pixels (venue_measure.bar_points through the projected squares' homography); the bar:
    the sim's median within 1 sigma of the real's per-gate-frame spread, per channel;
  * background luminance: V over the pixels outside every gate's projected outer square grown by
    30 %, 64-bin histograms; the overlap sum(min(p, q)) (1 = identical).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import venue_measure as vm  # noqa: E402

BINS = vm.BINS
OFFERED_NOT = ("not_fed", "not_offered", "")


def load(path, cols=None):
    import pyarrow.parquet as pq
    return pq.read_table(path, columns=cols).to_pandas()


def labels_by_frame(lab):
    """{frame_id: [(gate_id, range_outer, inner (4,2), outer (4,2), v (8,))]}"""
    out = {}
    lab = lab.sort_values(["frame_id", "gate_id", "kpt_idx"])
    for (f, g), d in lab.groupby(["frame_id", "gate_id"], sort=False):
        xy = d[["x", "y"]].to_numpy(float)
        out.setdefault(int(f), []).append((int(g), float(d.range_m_outer.iloc[0]), xy[:4], xy[4:], d.v.to_numpy(int)))
    return out


def cand_centre(r):
    c4 = np.asarray(r["corners4"], float).reshape(4, 2)
    if np.all(np.isfinite(c4)):
        return c4.mean(0)
    uv = np.asarray(r["uv8"], float).reshape(8, 2)
    ok = np.all(np.isfinite(uv), 1)
    if ok.any():
        return uv[ok].mean(0)
    if np.isfinite(r["center_u"]):
        return np.array([2 * r["center_u"] + 0.5, 2 * r["center_v"] + 0.5])     # the 960 tap -> 1920
    return None


def inside(pt, quad):
    import cv2
    q = np.asarray(quad, np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(q, (float(pt[0]), float(pt[1])), False) >= 0


def assign(df, labs):
    """gate_id and range per candidate row (-1 / nan: no gate)."""
    gid, rng = np.full(len(df), -1), np.full(len(df), np.nan)
    rows = df.to_dict("records")
    for i, r in enumerate(rows):
        gs = labs.get(int(r["frame_id"]), [])
        c = cand_centre(r)
        if c is None or not gs:
            continue
        best = None
        for g, R, inner, outer, v in gs:
            if np.all(np.isfinite(outer)) and inside(c, outer):
                if best is None or R < best[1]:
                    best = (g, R)
        if best:
            gid[i], rng[i] = best
    df = df.copy()
    df["gate"], df["gate_range"] = gid, rng
    return df


def bin_of(r):
    for lo, hi in BINS:
        if lo <= r < hi:
            return f"{lo}-{hi}"
    return None


def corner_residual(r, labs):
    c4 = np.asarray(r["corners4"], float).reshape(4, 2)
    if r["slot_set"] not in ("outer", "inner") or not np.all(np.isfinite(c4)) or r["gate"] < 0:
        return math.nan
    for g, R, inner, outer, v in labs.get(int(r["frame_id"]), []):
        if g == r["gate"]:
            ref = outer if r["slot_set"] == "outer" else inner
            if not np.all(np.isfinite(ref)):
                return math.nan
            return float(np.median(np.linalg.norm(c4 - ref, axis=1)))
    return math.nan


def table(df, frames, labs):
    """Per bin: the numbers of the module docstring."""
    df = df[df.frame_id.isin(frames)]
    pub = df[df.published]
    v2 = df[df.src == "v2"]
    out = {}
    nF = len(frames)
    gate_frames = {}
    for f in frames:
        for g, R, inner, outer, v in labs.get(f, []):
            if np.all(v[4:] > 0):
                gate_frames.setdefault(bin_of(R), set()).add((f, g))
    det = set(zip(pub.frame_id.astype(int), pub.gate.astype(int)))
    for lo, hi in BINS:
        b = f"{lo}-{hi}"
        gf = gate_frames.get(b, set())
        pb = pub[(pub.gate_range >= lo) & (pub.gate_range < hi)]
        vb = v2[(v2.gate_range >= lo) & (v2.gate_range < hi)]
        off = pb[~pb.map_status.isin(OFFERED_NOT)]
        res = pb.apply(lambda r: corner_residual(r, labs), axis=1) if len(pb) else []
        res = np.asarray(res, float)
        res = res[np.isfinite(res)]
        out[b] = {"gate_frames": len(gf), "gates_per_frame": len(gf) / nF,
                  "detection_rate": (len(gf & det) / len(gf)) if gf else math.nan,
                  "published_per_frame": len(pb) / nF,
                  "verdict_gate": float((vb.verdict == "gate").mean()) if len(vb) else math.nan,
                  "verdict_uncertain": float((vb.verdict == "uncertain").mean()) if len(vb) else math.nan,
                  "verdict_reject": float((vb.verdict == "reject").mean()) if len(vb) else math.nan,
                  "n_v2": int(len(vb)),
                  "no_hole": int((vb.verdict_reason.astype(str).str.split(":").str[0].str.split("(").str[0].str.strip()
                                  == "no_hole").sum()) if len(vb) and "verdict_reason" in vb else 0,
                  "corner_residual_px": float(np.median(res)) if len(res) else math.nan, "n_quads": int(len(res)),
                  "match_rate": float((off.map_status == "matched").mean()) if len(off) else math.nan,
                  "n_offered": int(len(off))}
    ng = pub[pub.gate < 0]
    out["no gate"] = {"published_per_frame": len(ng) / nF,
                      "false_share_of_published": len(ng) / len(pub) if len(pub) else math.nan,
                      "v2_rejects": int(((v2.gate < 0) & (v2.verdict == "reject")).sum()),
                      "match_rate_of_offered": float((ng[~ng.map_status.isin(OFFERED_NOT)].map_status == "matched").mean())
                      if len(ng[~ng.map_status.isin(OFFERED_NOT)]) else math.nan}
    return out


def image_stats(real_mkv, sim_mkv, first, frames, labs, step):
    """Ring chroma per gate-frame and background V histograms, both videos."""
    import cv2
    want = set(f for f in sorted(frames)[::step])
    pts = vm.bar_points(n=24)
    ring = {"real": [], "sim": []}
    hist = {"real": np.zeros(64), "sim": np.zeros(64)}
    for name, mkv in (("real", real_mkv), ("sim", sim_mkv)):
        for k, img in vm.video_frames(mkv, want):
            gs = labs.get(k, [])
            mask = np.ones(img.shape[:2], np.uint8)
            for g, R, inner, outer, v in gs:
                if not np.all(np.isfinite(outer)):
                    continue
                c = outer.mean(0)
                cv2.fillConvexPoly(mask, ((outer - c) * 1.3 + c).astype(np.int32), 0)
                if R <= 15.0 and np.all(v[4:] > 0):
                    H = cv2.getPerspectiveTransform(vm.face_square(vm.OUT_H).astype(np.float32), outer.astype(np.float32))
                    px = vm.sample(img, H, pts)
                    if len(px) > 0.8 * len(pts):
                        hsv = vm.bgr_to_hsv(px)
                        h = vm.hsv_median(hsv)
                        ring[name].append([vm.hue_wrap(h[0]), h[1], h[2], R])
            vv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2][mask > 0]
            hist[name] += np.histogram(vv, 64, (0, 256))[0]
    out = {}
    for name in ring:
        a = np.asarray(ring[name], float).reshape(-1, 4)
        out[name] = {"n": int(len(a)), "median": np.median(a[:, :3], 0).tolist() if len(a) else None,
                     "std": a[:, :3].std(0).tolist() if len(a) else None}
        out[name]["by_range"] = {}
        for lo, hi in BINS:
            s = a[(a[:, 3] >= lo) & (a[:, 3] < hi)]
            if len(s):
                out[name]["by_range"][f"{lo}-{hi}"] = {"n": int(len(s)), "median": np.median(s[:, :3], 0).tolist(),
                                                       "std": s[:, :3].std(0).tolist()}
    p, q = hist["real"] / hist["real"].sum(), hist["sim"] / hist["sim"].sum()
    out["background_v"] = {"overlap": float(np.minimum(p, q).sum()),
                           "real_median": float(np.searchsorted(np.cumsum(p), 0.5) * 4 + 2),
                           "sim_median": float(np.searchsorted(np.cumsum(q), 0.5) * 4 + 2),
                           "real_hist": p.tolist(), "sim_hist": q.tolist()}
    if out["real"]["median"] and out["sim"]["median"]:
        out["ring_within_1sigma"] = [abs(s - r) <= sd for s, r, sd in zip(out["sim"]["median"], out["real"]["median"],
                                                                         out["real"]["std"])]
    return out


def ring_red(real, sim, real_mkv, sim_mkv, frames, per_bin=60):
    """The ring's red dominance by range on the DETECTOR's quads (ros2.md "The far gate's missing
    hole"): gate-frames where both sides published a classical outer quad (`corners4`, slot_set
    outer) on the same gate, up to per_bin a bin evenly over the run; per side, the median of
    r - max(g, b) over the ring's bar points through that side's own quad. Not the labels' quads:
    on the real side those are the estimate's, 9-23 px off, which at range puts the band on the
    background and reads the real ring less red than it is."""
    import cv2
    fs = set(frames)

    def quads(df):
        d = df[df.published & (df.slot_set == "outer") & (df.gate >= 0) & df.frame_id.isin(fs)]
        out = {}
        for r in d.to_dict("records"):
            c4 = np.asarray(r["corners4"], float).reshape(4, 2)
            if np.all(np.isfinite(c4)):
                out.setdefault((int(r["frame_id"]), int(r["gate"])), (c4, float(r["gate_range"])))
        return out
    qr, qs = quads(real), quads(sim)
    common = sorted(set(qr) & set(qs))
    pick = {}
    for lo, hi in BINS:
        b = [k for k in common if lo <= qr[k][1] < hi]
        if b:
            idx = np.unique(np.linspace(0, len(b) - 1, min(per_bin, len(b))).round().astype(int))
            for i in idx:
                pick[b[i]] = f"{lo}-{hi}"
    want = {k[0] for k in pick}
    pts = vm.bar_points(n=24)
    red = {"real": {}, "sim": {}}
    for name, mkv, q in (("real", real_mkv, qr), ("sim", sim_mkv, qs)):
        for k, img in vm.video_frames(mkv, want):
            for (f, g), b in pick.items():
                if f != k:
                    continue
                H = cv2.getPerspectiveTransform(vm.face_square(vm.OUT_H).astype(np.float32), q[(f, g)][0].astype(np.float32))
                px = np.asarray(vm.sample(img, H, pts), float).reshape(-1, 3)
                if len(px) > 0.8 * len(pts):
                    red[name].setdefault(b, []).append(float(np.median(px[:, 2] - np.maximum(px[:, 0], px[:, 1]))))
    return {name: {b: {"n": len(v), "median": float(np.median(v))} for b, v in d.items()} for name, d in red.items()}


def fmt(v, pct=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    return f"{100 * v:.1f}" if pct else f"{v:.2f}"


def report(t_real, t_sim):
    lines = ["| bin (m) | gate-frames r/s | detection % r/s (bar) | published/frame r/s | v2 gate % r/s | v2 uncertain % r/s | "
             "v2 reject % r/s | corner residual px r/s | match % r/s (bar) |", "|---|---|---|---|---|---|---|---|---|"]
    for lo, hi in BINS:
        b = f"{lo}-{hi}"
        r, s = t_real[b], t_sim[b]

        def pair(k, pct=False, bar=False):
            txt = f"{fmt(r[k], pct)} / {fmt(s[k], pct)}"
            if bar and not (math.isnan(r[k]) or math.isnan(s[k])):
                d = 100 * (s[k] - r[k])
                txt += f" ({d:+.1f} pp, {'PASS' if abs(d) <= 5 else 'FAIL'})"
            return txt
        lines.append(f"| {b} | {r['gate_frames']} / {s['gate_frames']} | {pair('detection_rate', True, True)} | "
                     f"{pair('published_per_frame')} | {pair('verdict_gate', True, True)} | {pair('verdict_uncertain', True, True)} | "
                     f"{pair('verdict_reject', True, True)} | {pair('corner_residual_px')} | {pair('match_rate', True, True)} |")
    lines.append(f"| no gate | | | {fmt(t_real['no gate']['published_per_frame'])} / {fmt(t_sim['no gate']['published_per_frame'])} "
                 "| | | | | |")
    b = f"{BINS[-1][0]}-{BINS[-1][1]}"
    ng_r, ng_s = t_real["no gate"], t_sim["no gate"]
    lines += ["", "| extra | real / sim |", "|---|---|",
              f"| v2 `no_hole` rejects at {b} m | {t_real[b].get('no_hole', '-')} / {t_sim[b].get('no_hole', '-')} |",
              f"| false sightings: published off every gate, per frame | {fmt(ng_r['published_per_frame'])} / "
              f"{fmt(ng_s['published_per_frame'])} |",
              f"| false sightings: share of all published, % | {fmt(ng_r.get('false_share_of_published'), True)} / "
              f"{fmt(ng_s.get('false_share_of_published'), True)} |",
              f"| false sightings offered to the map and matched, % | {fmt(ng_r['match_rate_of_offered'], True)} / "
              f"{fmt(ng_s['match_rate_of_offered'], True)} |",
              f"| v2 rejects off every gate | {ng_r.get('v2_rejects', '-')} / {ng_s.get('v2_rejects', '-')} |"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", required=True)
    ap.add_argument("--sim", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--real-video", required=True)
    ap.add_argument("--sim-video", required=True)
    ap.add_argument("--first-frame", type=int, default=30)
    ap.add_argument("--img-step", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    cols = ["frame_id", "src", "published", "verdict", "verdict_reason", "corners4", "slot_set", "uv8", "center_u", "center_v",
            "map_status", "range_m"]
    real, sim = load(a.real, cols), load(a.sim, cols)
    labs = labels_by_frame(load(a.labels))
    # every frame each side processed (a frame with no candidate is in <run>.frames.parquet only)
    fr = [set(load(p[:-len(".parquet")] + ".frames.parquet", ["frame_id"]).frame_id.astype(int)) for p in (a.real, a.sim)]
    frames = sorted(fr[0] & fr[1])
    real, sim = assign(real, labs), assign(sim, labs)
    t_real, t_sim = table(real, frames, labs), table(sim, frames, labs)
    img = image_stats(a.real_video, a.sim_video, a.first_frame, frames, labs, a.img_step)
    img["ring_red_by_range"] = ring_red(real, sim, a.real_video, a.sim_video, frames)
    os.makedirs(a.out, exist_ok=True)
    res = {"frames": len(frames), "real": t_real, "sim": t_sim, "image": img}
    with open(os.path.join(a.out, "parity.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    md = report(t_real, t_sim)
    ir, isim, rr = img["real"], img["sim"], img["ring_red_by_range"]
    md += ("\n\nRing chroma (H about red, S, V; per gate-frame medians, range <= 15 m): real "
           f"{[round(x, 1) for x in ir['median']]} sd {[round(x, 1) for x in ir['std']]} (n {ir['n']}), sim "
           f"{[round(x, 1) for x in isim['median']]} sd {[round(x, 1) for x in isim['std']]} (n {isim['n']}); "
           f"within 1 sigma: {img.get('ring_within_1sigma')}\n"
           f"Background V: overlap {img['background_v']['overlap']:.3f}, median real {img['background_v']['real_median']:.0f} "
           f"sim {img['background_v']['sim_median']:.0f}\n"
           "Ring red dominance r - max(g, b) by range, on the detector's own outer quads where both published one "
           "(median per gate-frame), real / sim: "
           + ", ".join(f"{k} m {rr['real'][k]['median']:.0f} / {rr['sim'][k]['median']:.0f} (n {rr['real'][k]['n']})"
                       for k in (f"{lo}-{hi}" for lo, hi in BINS) if k in rr["real"] and k in rr["sim"]) + "\n")
    with open(os.path.join(a.out, "parity.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
