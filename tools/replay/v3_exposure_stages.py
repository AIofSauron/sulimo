#!/usr/bin/env python3
"""Where the classical detectors lose a labelled gate on a lighting / exposure variant of 0185, stage by stage.

    python3 tools/replay/v3_exposure_stages.py --honest-tools <realtest>/tools/learned --labels L.json \\
        --variant VARIANT_DIR --det V1pV2=ADAPTER_DIR --det V3=ADAPTER_DIR [--det net=ADAPTER_DIR] \\
        --out OUT.json [--no-masks]
    python3 tools/replay/v3_exposure_stages.py table OUT.json [OUT2.json ...]

Every (frame, labelled gate) of the honest real set (status accepted / fixed, range <= 18 m, a reference pose from
its hand-placed corners) on one variant (a directory read by tools/learned/augment/variant_io: the 0185 frames
blurred / re-lit) gets, per detector (a folder of v1pv2_frames.py adapter parquets on THOSE pixels):

  ok              a published row paired with the gate (the location-gain rule: box overlap, then the smallest median
                  corner error) whose PnP centre is within max(5 % of the gate's range, 0.3 m) of the reference's
  inaccurate      a published, paired row with >= 4 corners whose centre is off by more than that
  unpublished     a row on the gate with >= 4 corners within a quarter side of the labels', never published; the
                  sub-cause is its verdict / pose-trust / the classical stage (`why`)
  bearing_only    a published row on the gate with fewer than 4 usable corners (no position from it)
  no_corners      rows overlap the gate, none has 4 corners on it (the corner stage, or a merge with something else)
  no_candidate    nothing overlaps the gate (the mask or the segmentation)

and, from the pixels (not from any detector), what the ring looks like:

  ring_seed       share of the ring's pixels (outer quad minus inner, at the 960 tap) in v2's strong mask (the flown
                  red mask: R - max(G, B) >= 30, R >= 45, (R - max(G, B)) >= 0.35 R, then the chroma hysteresis)
  ring_mask       the same share in the segmenter's grown mask
  ring_clip       share of the ring's pixels with R >= 250 (the red channel clipped: the exposure is too long for
                  the light)
  ring_chroma     median (R - max(G, B)) / R on the ring
  ring_v          median max(B, G, R) on the ring
  ring_rb         median R - B on the ring

No detector is run here; the masks are the flown V1pV2 configuration's (NativeV2.segment_masks).
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "flight_client"))

OUT_HALF = 2.69875 / 2.0
IN_HALF = 1.394 / 2.0
OBJ = np.array([[-IN_HALF, -IN_HALF, 0], [IN_HALF, -IN_HALF, 0], [IN_HALF, IN_HALF, 0], [-IN_HALF, IN_HALF, 0],
                [-OUT_HALF, -OUT_HALF, 0], [OUT_HALF, -OUT_HALF, 0], [OUT_HALF, OUT_HALF, 0], [-OUT_HALF, OUT_HALF, 0]],
               np.float64)
# gollum at 1920 (calibration/gollum/camera_intrinsics.json), as tools/learned/train/location_gain.py
K1920 = np.array([[1267.531247318257, 0, 975.2170813794786], [0, 1263.8911853410805, 514.2445641223181], [0, 0, 1]])
DIST = np.array([0.07699069998321811, -0.2624513511893813, -0.002876392639068613, 0.00019867308035915373,
                 0.22977398976136928])
RANGE_MAX_M = 18.0
STAGES = ("ok", "inaccurate", "unpublished", "bearing_only", "no_corners", "no_candidate")


def pnp_centre(corners):
    """Gate centre in the camera frame (m) from (8, 2) pixel-centre corners at 1920 (NaN = absent), or None
    (tools/learned/train/location_gain.pnp_centre, the same solver so a shared bias cancels)."""
    import cv2
    c = np.asarray(corners, np.float64).reshape(8, 2)
    ok = np.isfinite(c).all(axis=1)
    if ok.sum() < 4:
        return None
    und = np.full((8, 2), np.nan)
    und[ok] = cv2.undistortPoints(c[ok].reshape(-1, 1, 2), K1920, DIST, P=K1920).reshape(-1, 2)
    idx = next((cand for cand in ([4, 5, 6, 7], [0, 1, 2, 3]) if ok[cand].all()), None)
    allidx = list(np.where(ok)[0])
    try:
        if idx is not None:
            _n, rv, tv, _ = cv2.solvePnPGeneric(OBJ[idx], und[idx], K1920, None, flags=cv2.SOLVEPNP_IPPE)
        else:
            _n, rv, tv, _ = cv2.solvePnPGeneric(OBJ[allidx], und[allidx], K1920, None, flags=cv2.SOLVEPNP_EPNP)
    except cv2.error:
        return None
    sols = []
    for r, t in zip(rv, tv):
        try:
            ok2, r2, t2 = cv2.solvePnP(OBJ[allidx], und[allidx], K1920, None, r.copy(), t.copy(), True,
                                       cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            continue
        if not ok2:
            continue
        proj, _ = cv2.projectPoints(OBJ[allidx], r2, t2, K1920, None)
        sols.append((float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - und[allidx]) ** 2, axis=1)))), t2.reshape(3)))
    if not sols:
        return None
    sols.sort(key=lambda s: s[0])
    t = sols[0][1]
    return t if t[2] > 0.3 else None


def ring_polygons(c1920):
    """(outer quad, inner quad) at the 960 tap from the labels, or None. A gate without all four outer corners has
    no ring polygon; a missing inner square is the outer one scaled by the opening's ratio about its centre."""
    c = np.asarray(c1920, float).reshape(8, 2)
    if not np.isfinite(c[4:8]).all():
        return None
    outer = (c[4:8] + 0.5) / 2.0 - 0.5
    if np.isfinite(c[0:4]).all():
        inner = (c[0:4] + 0.5) / 2.0 - 0.5
    else:
        ctr = outer.mean(axis=0)
        inner = ctr + (outer - ctr) * (IN_HALF / OUT_HALF)
    return outer, inner


def ring_stats(img, strong, grown, polys):
    import cv2
    H, W = img.shape[:2]
    outer, inner = polys
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(outer).astype(np.int32)], 255)
    cv2.fillPoly(m, [np.round(inner).astype(np.int32)], 0)
    sel = m > 0
    n = int(sel.sum())
    if n < 20:
        return None
    px = img[sel].astype(np.int32)
    b, g, r = px[:, 0], px[:, 1], px[:, 2]
    dom = r - np.maximum(g, b)
    return dict(ring_px=n, ring_seed=float((strong[sel] > 0).mean()), ring_mask=float((grown[sel] > 0).mean()),
                ring_clip=float((r >= 250).mean()), ring_chroma=float(np.median(dom / np.maximum(r, 1))),
                ring_v=float(np.median(np.maximum(np.maximum(b, g), r))), ring_rb=float(np.median(r - b)))


def classify(g, ref_t, rows, H):
    """(stage, why, err_m) of one labelled gate against one detector's rows of that frame (H.Detection plus the
    adapter columns kept in .extra)."""
    tol = max(0.05 * float(np.linalg.norm(ref_t)), 0.3)
    gb = H.box_of_corners(g.corners)
    over = [d for d in rows if H.boxes_overlap(gb, d.box) or H.boxes_overlap(g.prior_box, d.box)]
    if not over:
        return "no_candidate", "", None
    scored = []
    for d in over:
        err, _same = H.pair_errors(g, d)
        n_ok = int(np.isfinite(err).sum())
        med = float(np.nanmedian(err)) if n_ok else 1e9
        scored.append((med, n_ok, d))
    pub = sorted([s for s in scored if s[2].published], key=lambda s: s[0])
    for med, n_ok, d in pub:
        if int(np.isfinite(d.corners[:, 0]).sum()) < 4:
            continue
        t = pnp_centre(d.corners)
        if t is None:
            continue
        e = float(np.linalg.norm(t - ref_t))
        return ("ok" if e <= tol else "inaccurate"), d.extra.get("method", ""), e
    if pub:
        return "bearing_only", pub[0][2].extra.get("method", ""), None
    cand = sorted([s for s in scored if s[1] >= 4], key=lambda s: s[0])
    if cand:
        d = cand[0][2]
        x = d.extra
        if x.get("src") == "v2":
            if x.get("verdict") == "reject":
                why = "v2 verdict reject: " + str(x.get("verdict_reason", ""))[:40]
            elif x.get("gc_pose_trusted") is False:
                why = "v2 pose untrusted: " + ",".join(x.get("gc_reasons") or [])[:60]
            else:
                why = "v2 other: " + str(x.get("localize_reason", ""))[:40]
        else:
            why = "classical not published: " + str(x.get("method", ""))
        return "unpublished", why, None
    return "no_corners", ",".join(sorted({str(s[2].extra.get("src", "")) for s in scored})), None


def load_rows(H, folder, run_key):
    """{frame: [Detection with .extra]} -- honest_real_test's reader plus the columns that name a cause."""
    import pandas as pd
    path = os.path.join(folder, run_key.replace("gollum_", "") + ".parquet")
    df = pd.read_parquet(path)
    if df.empty:
        return {}
    keep = ["src", "method", "verdict", "verdict_reason", "gc_pose_trusted", "gc_reasons", "localize_reason"]
    dets = H._rows_to_detections(df, RANGE_MAX_M)
    # _rows_to_detections drops rows without a finite box and keeps the order otherwise: rebuild the order to attach
    out = collections.defaultdict(list)
    for fid, sub in df.groupby("frame_id", sort=False):
        ds = dets.get(int(fid), [])
        ok = sub[np.isfinite(sub[["x1", "y1", "x2", "y2"]].to_numpy(float)).all(axis=1)]
        assert len(ok) == len(ds), (fid, len(ok), len(ds))
        for d, (_i, r) in zip(ds, ok.iterrows()):
            d.extra = {k: (list(r[k]) if k == "gc_reasons" and r[k] is not None else r[k]) for k in keep if k in r}
            out[int(fid)].append(d)
    return out


def mine(a):
    sys.path.insert(0, a.honest_tools)
    from eval import honest_real_test as H
    lab = H.load_labels(a.labels)
    run_key = "gollum_0185_auto"
    dets = {}
    for spec in a.det:
        name, folder = spec.split("=", 1)
        dets[name] = load_rows(H, folder, run_key)
    by_frame = collections.defaultdict(list)
    for g in lab.gates:
        if g.frame_key[0] == run_key and g.scored and g.range_m <= RANGE_MAX_M:
            by_frame[g.frame_key[1]].append(g)
    masks = None
    if not a.no_masks:
        import params
        import v1pv2_frames as V
        V.build_detector("gollum", None, "V1pV2")
        import gate_v2_native as n
        import camera_model as cm
        core = n._native_module().NativeV2(n.config(cm.CAMERA_MATRIX, cm.DIST_COEFFS, V.TAP_W, V.TAP_H))
        sys.path.insert(0, os.path.join(REPO, "tools", "learned"))
        from augment import variant_io
        masks = {}
        want = sorted(by_frame)
        for k, img in variant_io.frames_from_dir(a.variant, a.first_frame, want):
            import cv2
            if img.shape[1] != V.TAP_W:
                img = cv2.resize(img, (V.TAP_W, V.TAP_H), interpolation=cv2.INTER_LINEAR)
            img = np.ascontiguousarray(img)
            strong, grown = core.segment_masks(img)
            for g in by_frame.get(int(k), []):
                polys = ring_polygons(g.corners)
                masks[(int(k), g.gate)] = None if polys is None else ring_stats(img, strong, grown, polys)
    recs = []
    for fr, gl in sorted(by_frame.items()):
        for g in gl:
            ref_t = pnp_centre(g.corners)
            if ref_t is None:
                continue
            rec = dict(frame=int(fr), gate=g.gate, range_m=float(np.linalg.norm(ref_t)), n_vis=g.n_vis,
                       cut=bool(g.cut), rear=bool(g.rear), side_px=float(g.side_px))
            if masks is not None:
                rec.update(masks.get((int(fr), g.gate)) or {})
            for name in dets:
                st, why, err = classify(g, ref_t, dets[name].get(int(fr), []), H)
                rec[name] = dict(stage=st, why=why, err=err)
            recs.append(rec)
    json.dump(dict(variant=os.path.abspath(a.variant), dets=[s.split("=", 1)[0] for s in a.det], gates=recs),
              open(a.out, "w"))
    print_table([a.out])


def print_table(paths, md=None):
    lines = []
    for p in paths:
        d = json.load(open(p))
        names = d["dets"]
        recs = d["gates"]
        lines.append("\n## %s (%d labelled gates)" % (os.path.basename(d["variant"]), len(recs)))
        lines.append("| stage | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for st in STAGES:
            lines.append("| %s | " % st + " | ".join(str(sum(r[n]["stage"] == st for r in recs)) for n in names) + " |")
        # where the last detector (the reference, e.g. the net) is ok and the first classical ones are not
        if len(names) >= 2:
            ref = names[-1]
            for n in names[:-1]:
                gap = [r for r in recs if r[ref]["stage"] == "ok" and r[n]["stage"] != "ok"]
                c = collections.Counter(r[n]["stage"] for r in gap)
                lines.append("%s ok, %s not: %d gates -- %s" % (ref, n, len(gap), dict(c.most_common())))
                why = collections.Counter(r[n]["why"] for r in gap if r[n]["stage"] in ("unpublished", "no_corners"))
                lines.append("   why (unpublished / no_corners): %s" % dict(why.most_common(8)))
                if gap and "ring_seed" in gap[0]:
                    for st in ("no_candidate", "no_corners", "unpublished", "inaccurate"):
                        sub = [r for r in gap if r[n]["stage"] == st and "ring_seed" in r]
                        if sub:
                            lines.append("   %s: n %d, ring_seed median %.2f, ring_mask %.2f, ring_clip %.2f, chroma "
                                         "%.2f, V %.0f, R-B %.0f, range %.1f m" % (
                                             st, len(sub), np.median([r["ring_seed"] for r in sub]),
                                             np.median([r["ring_mask"] for r in sub]),
                                             np.median([r["ring_clip"] for r in sub]),
                                             np.median([r["ring_chroma"] for r in sub]),
                                             np.median([r["ring_v"] for r in sub]), np.median([r["ring_rb"] for r in sub]),
                                             np.median([r["range_m"] for r in sub])))
    txt = "\n".join(lines)
    print(txt)
    if md:
        open(md, "w").write(txt + "\n")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "table":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("paths", nargs="+")
        ap.add_argument("--md")
        a = ap.parse_args()
        print_table(a.paths, a.md)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--honest-tools", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--first-frame", type=int, default=30)
    ap.add_argument("--det", action="append", required=True, help="NAME=ADAPTER_DIR; the LAST is the reference")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-masks", action="store_true")
    mine(ap.parse_args())


if __name__ == "__main__":
    main()
