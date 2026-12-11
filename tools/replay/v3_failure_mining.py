#!/usr/bin/env python3
"""Where V3 does not deliver a gate that is in view: per (frame, gate) outcome and cause, from ground truth.

    python3 tools/replay/v3_failure_mining.py mine  --labels L.parquet --sightings S.parquet --out OUT.parquet [--name SET]
    python3 tools/replay/v3_failure_mining.py table OUT.parquet [OUT2.parquet ...] [--md FILE]
    python3 tools/replay/v3_failure_mining.py draw  --records OUT.parquet --bucket NAME --video SET_DIR_or_mkv
                                                    --sightings S.parquet --out DIR [--n 6] [--first-frame K]

A *gate in view* is a (frame, gate) of the ground truth with at least two corners labelled visible
(v == 2) and a range of at most `RANGE_MAX_M` (18 m, the flight path's LOC_MAX_RANGE_M: a gate past
it is never fused, so a miss there costs nothing).

Outcome of each gate in view, from the detector's PUBLISHED rows (`sightings.published`):

    ranged_ok     a published row on that gate with a range, within `RANGE_TOL` of the label's
    ranged_wrong  a published, ranged row on it whose range is off by more than that (or its corners
                  sit more than `CORNER_WRONG_PX` from the label's on the median)
    bearing_only  only rows without a range (partial / bbox / far bearing / pose untrusted)
    none          no published row on that gate

A published row belongs to a gate when it shares at least two corners with the label's within
`CORNER_MATCH_PX` (1920 px), or, for a row with no corners (partial, bbox, centroid), when its bbox
and the label's visible-corner bbox have IoU >= `BOX_IOU`.  A published row that belongs to no gate
in view is an *extra* (counted per frame in `table`).

Where the outcome is none / bearing_only / ranged_wrong, `stage` says where the gate died, read from
the candidates the detector made and did not publish: `no_candidate` (nothing overlaps the gate:
mask / segmentation / corner extraction), `rejected:<reason>` (a candidate overlaps it and carries
the reason it was dropped), `published_other` (the gate's blob is published as another gate).

`bucket` is the first cause that applies to a failed gate, in this order (a gate that is both close
and clipped is "close_range", etc.); the order is the one that makes each bucket a distinct
engineering target:

    passing_under_2m a gate is within PASS_M with a labelled corner in the picture: it fills the frame with a post or a
                     bar, no detector can read a gate from it, and every other gate in the frame is behind it
                     (checked by eye on the drawn frames)
    stacked_gate_9   gate ids 8 / 9 (9t / 9b): two frames stacked
    nested           another gate's labelled corners occlude this one's (v == 1 corners), or this gate
                     is partly behind a nearer one
    close_clipped    range < CLOSE_M and corners outside the image (v == 0 with the gate this near)
    close_full       range < CLOSE_M, whole ring in the image
    clipped_2_3_corners / clipped_4plus   corners outside the image at CLOSE_M or more, split by how many are visible
    edge_on          the labelled outer ring's width / height < EDGE_ON_ASPECT (a gate seen > ~60 deg off axis)
    full_2_3_corners only 2 or 3 corners visible and nothing clipped or occluded to explain it
    mid_range_full   everything else: a whole gate at 3-18 m the detector did not deliver (segmentation,
                     lighting, blur, merge with background red)

No global state: every constant is a module constant (read only).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

RANGE_MAX_M = 18.0
CLOSE_M = 3.0
PASS_M = 2.0
RANGE_TOL = 0.15
CORNER_MATCH_PX = 12.0
CORNER_WRONG_PX = 15.0
BOX_IOU = 0.3
EDGE_ON_ASPECT = 0.45
STACKED_IDS = (8, 9)
IMG_W, IMG_H = 1920.0, 1080.0

BUCKETS = ("passing_under_2m", "stacked_gate_9", "nested", "close_clipped", "close_full", "clipped_2_3_corners", "clipped_4plus",
           "edge_on", "full_2_3_corners", "mid_range_full")


# ----------------------------------------------------------------- ground truth

def gate_table(labels):
    """{(frame, gate): dict(pts[8,2], v[8], range) } from a labels dataframe (gt_corners schema)."""
    out = {}
    cols = labels[["frame_id", "gate_id", "kpt_idx", "x", "y", "v", "range_m_outer", "range_m_inner"]].to_numpy()
    for fr, gid, k, x, y, v, ro, ri in cols:
        key = (int(fr), int(gid))
        g = out.get(key)
        if g is None:
            g = out[key] = {"pts": np.full((8, 2), np.nan), "v": np.zeros(8, int), "range": float("nan")}
        k = int(k)
        g["pts"][k] = (x, y)
        g["v"][k] = int(v)
        r = ro if not math.isnan(ro) else ri
        if not math.isnan(r):
            g["range"] = float(r)
    return out


def effective_visibility(gates):
    """Per gate of one frame: adds g["eff"] (bool[8]: the corner is in the picture and nothing nearer hides it) and
    g["hidden_by_gate"] (int: corners inside a NEARER gate's labelled bbox).

    v == 2 is a corner the renderer saw. v == 1 is a corner in the picture the renderer or the PnP-derived label
    did not count as seen: the ring's own thickness hides the rear inner corners of an oblique gate (sim), and the
    0185 labels derive them from the board's PnP. Those are physically in view, so they count, unless they lie
    inside the bbox of a nearer gate, which hides them (a nested gate)."""
    for gid, g in gates.items():
        near = [(gt_bbox(o)) for k, o in gates.items() if k != gid and o["range"] < g["range"]]
        near = [b for b in near if b is not None]
        eff = np.zeros(8, bool)
        hidden = 0
        for k in range(8):
            if g["v"][k] == 2:
                eff[k] = True
            elif g["v"][k] == 1 and not np.isnan(g["pts"][k]).any():
                x, y = g["pts"][k]
                if not (0.0 <= x <= IMG_W and 0.0 <= y <= IMG_H):
                    continue
                if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in near):
                    hidden += 1
                else:
                    eff[k] = True
        g["eff"] = eff
        g["hidden_by_gate"] = hidden


def gt_bbox(g):
    ok = g["v"] >= 1
    p = g["pts"][ok]
    if len(p) == 0:
        return None
    p = p[~np.isnan(p).any(axis=1)]
    if len(p) == 0:
        return None
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def edge_on_aspect(g):
    """outer-ring width / height from its labelled corners (slots 4..7 = TL TR BR BL); nan when < 4 labelled."""
    o = g["pts"][4:8]
    if np.isnan(o).any():
        return float("nan")
    w = 0.5 * (np.hypot(*(o[1] - o[0])) + np.hypot(*(o[2] - o[3])))
    h = 0.5 * (np.hypot(*(o[3] - o[0])) + np.hypot(*(o[2] - o[1])))
    return float(w / h) if h > 1e-6 else float("nan")


# ----------------------------------------------------------------- sighting rows

def _arr(x, n):
    a = np.asarray(x, dtype=float).reshape(-1)
    return a if a.size == n else np.full(n, np.nan)


def row_corners(r):
    """{label slot: (x, y)} of a sighting row's own corners, 1920 px; empty for a row without corners."""
    out = {}
    uv8 = r.get("uv8")
    if uv8 is not None:
        uv = _arr(uv8, 16).reshape(8, 2)
        vis = np.asarray(r.get("vis8", [0] * 8)).reshape(-1)
        for k in range(8):
            if k < len(vis) and vis[k] > 0 and not np.isnan(uv[k]).any():
                out[k] = (float(uv[k, 0]), float(uv[k, 1]))
    if out:
        return out
    c4 = r.get("corners4")
    if c4 is not None:
        c = _arr(c4, 8).reshape(4, 2)
        if not np.isnan(c).any():
            slot = str(r.get("slot_set") or "")
            base = 0 if slot == "inner" else 4
            for j in range(4):
                out[base + j] = (float(c[j, 0]), float(c[j, 1]))
    return out


def row_bbox(r):
    """bbox at 1920 (the sighting stores the 960 tap's)."""
    try:
        b = (float(r["x1"]) * 2.0, float(r["y1"]) * 2.0, float(r["x2"]) * 2.0, float(r["y2"]) * 2.0)
    except (KeyError, TypeError, ValueError):
        return None
    return None if any(math.isnan(v) for v in b) else b


def is_ranged(r):
    rg = r.get("range_m")
    if rg is None or (isinstance(rg, float) and math.isnan(rg)):
        return False
    if bool(r.get("far_bearing", False)):
        return False
    t = r.get("range_trusted")
    return t is None or bool(t)


def match_row_to_gate(r, g):
    """(belongs, corner_err_px_median or nan, n_close)."""
    rc = row_corners(r)
    n_close, errs = 0, []
    for k, (x, y) in rc.items():
        if g["v"][k] >= 1 and not np.isnan(g["pts"][k]).any():
            d = math.hypot(x - g["pts"][k, 0], y - g["pts"][k, 1])
            errs.append(d)
            if d <= CORNER_MATCH_PX:
                n_close += 1
    if n_close >= 2:
        return True, float(np.median(errs)), n_close
    bb, gb = row_bbox(r), gt_bbox(g)
    if bb is not None and gb is not None and _iou(bb, gb) >= BOX_IOU:
        return True, (float(np.median(errs)) if errs else float("nan")), n_close
    return False, float("nan"), n_close


# ----------------------------------------------------------------- mining

def mine(labels, sightings, name=""):
    """One record per gate in view; returns (records, extras_per_frame_rows, n_frames)."""
    gt = gate_table(labels)
    by_frame = {}
    for (fr, gid), g in gt.items():
        by_frame.setdefault(fr, {})[gid] = g
    srows = sightings.to_dict("records")
    s_by_frame = {}
    for r in srows:
        s_by_frame.setdefault(int(r["frame_id"]), []).append(r)
    frames = sorted(set(s_by_frame) | set(by_frame))
    recs, extras = [], []
    for fr in frames:
        gates = by_frame.get(fr, {})
        rows = s_by_frame.get(fr, [])
        pub = [r for r in rows if bool(r.get("published"))]
        unp = [r for r in rows if not bool(r.get("published"))]
        all_gates = gates
        gates = {k: g for k, g in gates.items() if not math.isnan(g["range"])}
        effective_visibility(gates)
        # a gate within PASS_M with any labelled corner fills the picture with a post or a bar: every other gate
        # in that frame is behind it
        pass_frame = any(g["range"] < PASS_M and int((g["v"] >= 1).sum()) >= 1 for g in gates.values())
        in_view = {gid: g for gid, g in gates.items()
                   if int(g["eff"].sum()) >= 2 and g["range"] <= RANGE_MAX_M}
        claimed = set()
        nearest = min(in_view, key=lambda k: in_view[k]["range"]) if in_view else None
        for gid, g in sorted(in_view.items()):
            best = None            # (rank, row, err)
            n_pub_rows = 0
            for i, r in enumerate(pub):
                ok, err, nclose = match_row_to_gate(r, g)
                if not ok:
                    continue
                claimed.add(i)
                n_pub_rows += 1
                ranged = is_ranged(r)
                rel = (abs(float(r["range_m"]) - g["range"]) / g["range"]) if ranged else float("nan")
                wrong = ranged and (rel > RANGE_TOL or (not math.isnan(err) and err > CORNER_WRONG_PX))
                rank = 3 if (ranged and not wrong) else (2 if (not ranged) else 1)
                rg = r.get("range_m")
                rel_any = (abs(float(rg) - g["range"]) / g["range"]) if (rg is not None and not (isinstance(rg, float) and math.isnan(rg))) else float("nan")
                if best is None or rank > best[0]:
                    best = (rank, r, err, rel, rel_any)
            if best is None:
                outcome, mrow, err, rel, rel_any = "none", None, float("nan"), float("nan"), float("nan")
            else:
                outcome = {3: "ranged_ok", 2: "bearing_only", 1: "ranged_wrong"}[best[0]]
                mrow, err, rel, rel_any = best[1], best[2], best[3], best[4]
            stage, detail = "", ""
            if outcome != "ranged_ok":
                stage, detail = _stage(g, unp, pub, outcome)
            cb = _best_candidate(g, unp) if outcome != "ranged_ok" else {}
            nlab = int((g["v"] >= 1).sum())
            recs.append({
                "set": name, "frame": fr, "gate": gid, "range_m": g["range"],
                "n_vis": int(g["eff"].sum()), "n_seen": int((g["v"] == 2).sum()), "n_occl": g["hidden_by_gate"],
                "n_off": int((g["v"] == 0).sum()), "n_lab": nlab,
                "aspect": edge_on_aspect(g), "outcome": outcome, "stage": stage, "stage_detail": detail,
                "method": (mrow or {}).get("method", ""), "range_rel_err": rel, "pub_rel_any": rel_any, "corner_err_px": err,
                "pub_trusted": (bool(mrow.get("range_trusted")) if mrow is not None else False),
                "pub_pose_trusted": (str(mrow.get("pose_trusted")) if mrow is not None else ""),
                "pub_ncorn": (int(mrow.get("n_corners", -1) or -1) if mrow is not None else -1),
                "pub_reproj": (float(mrow["reproj_px"]) if mrow is not None and mrow.get("reproj_px") is not None else float("nan")),
                "n_rows": n_pub_rows, "nearest": gid == nearest, "pass_frame": pass_frame,
                "cand_rel": cb.get("rel", float("nan")), "cand_method": cb.get("method", ""),
                "cand_reason": cb.get("reason", ""), "cand_reproj": cb.get("reproj", float("nan")),
                "cand_ncorn": cb.get("ncorn", -1), "cand_trusted": cb.get("trusted", False),
                "cand_err_px": cb.get("err", float("nan")),
            })
        for i, r in enumerate(pub):
            if i in claimed:
                continue
            # an extra: belongs to no gate in view (it may sit on a far / unlabelled gate or on clutter)
            hit_any = any(match_row_to_gate(r, g)[0] for g in all_gates.values())
            extras.append({"set": name, "frame": fr, "method": r.get("method", ""), "src": r.get("src", ""),
                           "ranged": bool(is_ranged(r)), "range_m": float(r.get("range_m", float("nan")) or float("nan")),
                           "on_labelled_gate": bool(hit_any)})
    return recs, extras, len(frames)


def _best_candidate(g, unp):
    """The unpublished candidate on this gate whose pose range is closest to the label's: the upper bound of
    what a rescue rule could recover."""
    best = {}
    for r in unp:
        ok, err, _n = match_row_to_gate(r, g)
        if not ok:
            continue
        rg = r.get("range_m")
        if rg is None or (isinstance(rg, float) and math.isnan(rg)):
            continue
        # only rows that carry a pose-derived range: a v2 pose, or a classical fit (not a bbox / bearing row)
        if str(r.get("src")) == "v2" and int(r.get("n_corners", 0) or 0) < 3:
            continue
        rel = abs(float(rg) - g["range"]) / g["range"]
        if not best or rel < best["rel"]:
            best = {"rel": rel, "method": str(r.get("method", "")),
                    "reason": str(r.get("verdict_reason") or r.get("localize_reason") or ""),
                    "reproj": float(r.get("reproj_px", float("nan")) if r.get("reproj_px") is not None else float("nan")),
                    "ncorn": int(r.get("n_corners", -1) or -1),
                    "trusted": bool(r.get("pose_trusted") or False), "err": err}
    return best


def _stage(g, unp, pub, outcome):
    """Where a failed gate died, from the candidates overlapping it."""
    cands = []
    for r in unp:
        ok, err, nclose = match_row_to_gate(r, g)
        if ok:
            cands.append(r)
    if outcome == "ranged_wrong":
        return "published_wrong_fit", ""
    if outcome == "bearing_only":
        # why it is not ranged: the best matching published row's reason, else its method
        return "published_unranged", ""
    if not cands:
        # does a published row overlap it loosely (a bigger blob published as another gate)?
        gb = gt_bbox(g)
        for r in pub:
            bb = row_bbox(r)
            if bb is not None and gb is not None and _iou(bb, gb) >= 0.1:
                return "published_other", ""
        return "no_candidate", ""
    # the most informative reason: prefer a v2 row's localize / verdict reason
    for r in cands:
        vr = str(r.get("verdict_reason") or "")
        lr = str(r.get("localize_reason") or "")
        if vr and vr != "opening_ok" and str(r.get("verdict") or "") == "reject":
            return "rejected:verdict", vr
        if lr and not lr.startswith("ok"):
            return "rejected:" + lr.split()[0].split("=")[0], lr
        if vr and vr != "opening_ok":
            return "rejected:verdict", vr
    return "rejected:other", ""


def bucket_of(rec):
    if rec["range_m"] < PASS_M or rec.get("pass_frame", False):
        return "passing_under_2m"
    if rec["gate"] in STACKED_IDS:
        return "stacked_gate_9"
    if rec["n_occl"] > 0:
        return "nested"
    clipped = rec["n_off"] > 0 and rec["n_lab"] < 8
    if rec["range_m"] < CLOSE_M:
        return "close_clipped" if clipped else "close_full"
    if clipped:
        return "clipped_2_3_corners" if rec["n_vis"] < 4 else "clipped_4plus"
    a = rec["aspect"]
    if not math.isnan(a) and a < EDGE_ON_ASPECT:
        return "edge_on"
    if rec["n_vis"] < 4:
        return "full_2_3_corners"
    return "mid_range_full"


# ----------------------------------------------------------------- tables

def summarise(recs, extras, n_frames):
    import collections
    tot = collections.Counter(r["outcome"] for r in recs)
    by_b = {b: collections.Counter() for b in BUCKETS}
    st = {b: collections.Counter() for b in BUCKETS}
    inview = {b: 0 for b in BUCKETS}
    for r in recs:
        b = bucket_of(r)
        inview[b] += 1
        by_b[b][r["outcome"]] += 1
        if r["outcome"] != "ranged_ok":
            st[b][r["stage"]] += 1
    # frame level: a frame with a gate in view and no ranged_ok fix on any gate is SILENT; its cost goes to the
    # bucket of the nearest gate in view (the one the flight most needs)
    fr = {}
    for r in recs:
        fr.setdefault((r["set"], r["frame"]), []).append(r)
    silent = {b: 0 for b in BUCKETS}
    n_gate_frames = n_ok_frames = 0
    for _k, rs in fr.items():
        n_gate_frames += 1
        if any(r["outcome"] == "ranged_ok" for r in rs):
            n_ok_frames += 1
        else:
            near = min(rs, key=lambda r: r["range_m"])
            silent[bucket_of(near)] += 1
    near_cost = {b: 0 for b in BUCKETS}
    for r in recs:
        if r.get("nearest") and r["outcome"] != "ranged_ok":
            near_cost[bucket_of(r)] += 1
    return {"n_frames": n_frames, "n_in_view": len(recs), "outcomes": dict(tot),
            "frames_with_gate": n_gate_frames, "frames_with_ranged_ok": n_ok_frames,
            "silent_frames": silent, "nearest_cost": near_cost,
            "buckets": {b: {"in_view": inview[b], **dict(by_b[b]), "stages": dict(st[b])} for b in BUCKETS},
            "extras": len(extras), "extras_not_on_labelled_gate": sum(1 for e in extras if not e["on_labelled_gate"])}


def md_table(summaries):
    """summaries: {set: summarise()}."""
    lines = []
    for name, s in summaries.items():
        lines.append("### %s: %d frames, %d gate-in-view instances (<= %.0f m, >= 2 corners)" % (
            name, s["n_frames"], s["n_in_view"], RANGE_MAX_M))
        o = s["outcomes"]
        n = max(1, s["n_in_view"])
        lines.append("ranged_ok %d (%.1f %%), bearing_only %d, ranged_wrong %d, none %d; extra published rows %d (%.3f / frame), of which on no labelled gate %d" % (
            o.get("ranged_ok", 0), 100.0 * o.get("ranged_ok", 0) / n, o.get("bearing_only", 0),
            o.get("ranged_wrong", 0), o.get("none", 0), s["extras"], s["extras"] / max(1, s["n_frames"]),
            s["extras_not_on_labelled_gate"]))
        lines.append("frames with a gate in view %d, of them with a ranged ok fix on some gate %d (%.1f %%), silent %d" % (
            s["frames_with_gate"], s["frames_with_ranged_ok"], 100.0 * s["frames_with_ranged_ok"] / max(1, s["frames_with_gate"]),
            s["frames_with_gate"] - s["frames_with_ranged_ok"]))
        lines.append("")
        lines.append("| bucket | in view | ranged ok | bearing only | ranged wrong | none | cost (not ranged ok) | nearest-gate cost | silent frames | where the failures died |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for b in BUCKETS:
            d = s["buckets"][b]
            cost = d["in_view"] - d.get("ranged_ok", 0)
            stg = ", ".join("%s %d" % kv for kv in sorted(d["stages"].items(), key=lambda kv: -kv[1])[:4])
            lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | **%d** | %s |" % (
                b, d["in_view"], d.get("ranged_ok", 0), d.get("bearing_only", 0), d.get("ranged_wrong", 0),
                d.get("none", 0), cost, s["nearest_cost"][b], s["silent_frames"][b], stg))
        lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------- drawing

def draw_frame(img, gates, pub_rows, unp_rows, title):
    """img 960x540 BGR (the tap); everything is drawn at tap scale. GT: green = visible corner, yellow = occluded;
    published rows: red boxes and corner dots; unpublished candidates: grey boxes."""
    import cv2
    out = img.copy()
    for gid, g in gates.items():
        for k in range(8):
            if g["v"][k] >= 1 and not np.isnan(g["pts"][k]).any():
                c = (0, 255, 0) if g["v"][k] == 2 else (0, 255, 255)
                cv2.circle(out, (int(g["pts"][k, 0] / 2), int(g["pts"][k, 1] / 2)), 4, c, -1)
        bb = gt_bbox(g)
        if bb is not None:
            cv2.putText(out, "g%d %.1fm" % (gid, g["range"]), (int(bb[0] / 2), max(12, int(bb[1] / 2) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    for r, col in [(r, (130, 130, 130)) for r in unp_rows] + [(r, (0, 0, 255)) for r in pub_rows]:
        bb = row_bbox(r)
        if bb is not None:
            cv2.rectangle(out, (int(bb[0] / 2), int(bb[1] / 2)), (int(bb[2] / 2), int(bb[3] / 2)), col, 1)
        for k, (x, y) in row_corners(r).items():
            cv2.circle(out, (int(x / 2), int(y / 2)), 3, col, 1)
        if col == (0, 0, 255) and bb is not None:
            lab = "%s %s" % (str(r.get("method", ""))[:22], ("%.1fm" % r["range_m"]) if is_ranged(r) else "bearing")
            cv2.putText(out, lab, (int(bb[0] / 2), int(min(IMG_H // 2 - 4, int(bb[3] / 2) + 12))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.putText(out, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--labels", required=True)
    m.add_argument("--sightings", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--name", default="")
    m.add_argument("--frame-offset", type=int, default=0, help="add to the sightings' frame_id to meet the labels'")
    t = sub.add_parser("table")
    t.add_argument("records", nargs="+")
    t.add_argument("--md")
    t.add_argument("--pool", help="also print every input pooled under this name")
    d = sub.add_parser("draw", help="draw failed gates of one bucket: ground truth green / yellow, published red, candidates grey")
    d.add_argument("--records", required=True)
    d.add_argument("--labels", required=True)
    d.add_argument("--sightings", required=True)
    d.add_argument("--video", required=True, help="a variant directory (frames_960.mkv + variant.json) or a plain .mkv")
    d.add_argument("--first-frame", type=int, default=0, help="camera frame = frame_id + this (variant sets: variant.json first_frame)")
    d.add_argument("--bucket", default="", help="the bucket whose failures are drawn (not with --frames)")
    d.add_argument("--frames", default="", help="comma list of frame_ids: draw exactly these (every gate in them, any outcome)")
    d.add_argument("--outcomes", default="none,bearing_only,ranged_wrong")
    d.add_argument("--n", type=int, default=6)
    d.add_argument("--stage", default="", help="only failures whose stage starts with this")
    d.add_argument("--nearest-only", action="store_true")
    d.add_argument("--out", required=True)
    d.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    import pandas as pd
    if a.cmd == "mine":
        lab = pd.read_parquet(a.labels)
        sig = pd.read_parquet(a.sightings)
        if a.frame_offset:
            sig = sig.assign(frame_id=sig.frame_id + a.frame_offset)
        recs, extras, nfr = mine(lab, sig, a.name or os.path.basename(a.out))
        pd.DataFrame(recs).to_parquet(a.out)
        pd.DataFrame(extras).to_parquet(a.out.replace(".parquet", ".extras.parquet"))
        with open(a.out.replace(".parquet", ".frames.json"), "w") as f:
            json.dump({"n_frames": nfr}, f)
        print(json.dumps(summarise(recs, extras, nfr)["outcomes"]))
    elif a.cmd == "table":
        sums = {}
        pr, pe, pn = [], [], 0
        for p in a.records:
            r = pd.read_parquet(p)
            e = pd.read_parquet(p.replace(".parquet", ".extras.parquet"))
            nfr = json.load(open(p.replace(".parquet", ".frames.json")))["n_frames"]
            sums[os.path.basename(p).replace(".parquet", "")] = summarise(r.to_dict("records"), e.to_dict("records"), nfr)
            pr += r.to_dict("records")
            pe += e.to_dict("records")
            pn += nfr
        if a.pool:
            sums[a.pool] = summarise(pr, pe, pn)
        txt = md_table(sums)
        if a.md:
            with open(a.md, "w") as f:
                f.write(txt)
        print(txt)
    elif a.cmd == "draw":
        import cv2
        sys.path.insert(0, os.path.join(REPO, "tools", "learned", "augment"))
        import variant_io
        rec = pd.read_parquet(a.records)
        rec["bucket"] = [bucket_of(x) for x in rec.to_dict("records")]
        want = set(a.outcomes.split(","))
        if a.frames:
            pick = [int(x) for x in a.frames.split(",")]
            sel = rec[rec.frame.isin(pick)]
            a.bucket = a.bucket or "frames"
        else:
            sel = rec[(rec.bucket == a.bucket) & rec.outcome.isin(want)]
            if a.stage:
                sel = sel[sel.stage.str.startswith(a.stage)]
            if a.nearest_only:
                sel = sel[sel.nearest]
            if sel.empty:
                print("no failed gate in", a.bucket)
                return 0
            frames = sorted(sel.frame.unique())
            step = max(1, len(frames) // a.n)
            pick = frames[step // 2::step][:a.n]
        gt = gate_table(pd.read_parquet(a.labels))
        sig = pd.read_parquet(a.sightings)
        sig = sig[sig.frame_id.isin(pick)].to_dict("records")
        v = variant_io.open_variant(a.video)
        os.makedirs(a.out, exist_ok=True)
        got = dict(v.frames([f + a.first_frame for f in pick]))
        for f in pick:
            img = got.get(f + a.first_frame)
            if img is None:
                continue
            gates = {gid: g for (fr, gid), g in gt.items() if fr == f and int((g["v"] >= 1).sum()) >= 1
                     and not math.isnan(g["range"]) and g["range"] <= RANGE_MAX_M}
            rows = [r for r in sig if int(r["frame_id"]) == f]
            fails = sel[sel.frame == f]
            title = "frame %d  %s  %s" % (f, a.bucket, "; ".join("g%d %s %s" % (r.gate, r.outcome, r.stage) for r in fails.itertuples()))
            im = draw_frame(img, gates, [r for r in rows if r.get("published")], [r for r in rows if not r.get("published")], title)
            cv2.imwrite(os.path.join(a.out, "%s%s_frame_%05d.jpg" % (a.tag, a.bucket, f)), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print("drew", len(pick), "frames into", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
