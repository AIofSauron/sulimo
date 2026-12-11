#!/usr/bin/env python3
"""V1pV2 / V3 scored on the corner LABELS (tools/learned labels_<session>.parquet): the sweep's
objective once labels exist (C-A2 stage 1; v3_sweep.py's proxies are what this replaces).

    python3 tools/replay/v3_labels.py score --labels-dir DIR --run SID=ADAPTER_OUT/SID.parquet ...
    python3 tools/replay/v3_labels.py oat   --labels-dir DIR --sessions S.tsv --base BASE_DIR --out DIR [--jobs 5]

WHAT IS THE TRUTH. A label INSTANCE is one (frame_id, gate_id) of the parquet. It is ACCEPTED when
`verified` is pnp / partial / carried, and REJECTED otherwise (still a gate, just not a label).
Its corners are kpt_idx 0-3 inner TL,TR,BR,BL and 4-7 outer, in distorted 1920 px. Only corners
with v == 2 are scored. A frame is LABELLED when the parquet has any row on it. It is "ALL GATES
LABELLED" when it is labelled and every instance on it is accepted. FP is counted only on those
frames: a gate the labeller rejected or never reached cannot make a publication false. The label
frame_id is the video's file frame, which is the adapter's frame_id.

WHAT IS THE PREDICTION. Only the adapter's PUBLISHED rows count, because that is what the flight
consumes.
  * Bbox: x1..x2 at the 960 tap, x2 to 1920.
  * Corners: v2 rows give uv8 slots with vis8 == 2. Classical / partial rows give corners4 on the
    slots their slot_set names (inner 0-3, outer 4-7); with no slot_set they give none.

MATCHING. A published row OVERLAPS an instance when the IoU of their 1920 px boxes is >= 0.3, or
when each box holds the other's centre, or when the row's box holds two of the instance's finite
corners, the box padded by max(8 px, 5 % of its side) (a partial label's box is a line when
only two corners are in frame). The instance's box is
built from its finite corners, any v.
  IR   accepted instances with >= 1 v==2 corner that some published row overlaps
  C6   their v==2 corners for which an overlapping row has the SAME slot within 6 px; C3 the same
       at 3 px. An unrecovered instance's corners count as misses.
  FP   published rows on all-labelled frames that overlap no instance (accepted or rejected), per
       all-labelled frame. Not judged (`judged`): rows ranged >= 18 m (labels end at 18 m, D-119), and
       the classical near-field modes on a frame-filling gate (a label at 0-3 m on the frame, or the
       row's box >= 60 % of the frame). Both are MONITORED instead, per labelled frame: far rows /
       frame and nf rows / frame, each with a bar of <= 1.1 x the A0 value, so a configuration cannot
       buy J by flooding publications nobody judges.
  J  = C6 + 0.5 C3 + 0.5 IR - 100 FP/frame

STRATA.
  * Range: the instance's range_m_outer, else range_m_inner; bins 0-3, 3-6, 6-10, 10-18 m, and
    "unranged" (partial instances carry no range).
  * Kind: the instance's `verified` (pnp, partial, carried).
  * Omega: the frame's gyro_dps from frames_index_<session>.parquet; bins 0-50, 50-150, 150-300,
    300+ deg/s.
  * FP is stratified by omega only, since a false publication has no labelled range.

CONFIDENCE. Block bootstrap: 30-frame blocks of consecutive file frames, per session, resampled
together across sessions, 1000 times, 2.5 / 97.5 %. `diff` resamples the SAME blocks for base and
candidate and reports dJ with its CI (paired).
"""
import argparse
import collections
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BLOCK = 30
BOOT = 1000
RANGE_BINS = ((0, 3), (3, 6), (6, 10), (10, 18))
OMEGA_BINS = ((0, 50), (50, 150), (150, 300), (300, math.inf))
ACCEPTED = ("pnp", "partial", "carried")
FP_MAX_RANGE_M = 18.0   # labels end at 18 m (verify's max_range_m, D-119): a farther publication is unjudged
NEAR_FIELD = ("hsv+centroid", "hsv+nf-")
NF_NEAR_M = 3.0          # the near-field exemption needs a label at 0-3 m on the frame ...
NF_COVER = 0.60          # ... or the row's box covering this share of the 1920x1080 frame
FRAME_AREA = 1920.0 * 1080.0
TAP_SCALE = 2.0          # adapter x1..y2 at the 960 tap -> 1920
# per frame and stratum: n_inst, hit, n_corner, c6, c3 ; FP: n_fp ; frame counters
K_INST, K_HIT, K_COR, K_C6, K_C3 = range(5)


def _bin(x, bins):
    if x is None or x != x:
        return None
    for lo, hi in bins:
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}" if hi != math.inf else f"{lo:g}+"
    return None


def load_labels(labels_dir, sid):
    import pyarrow.parquet as pq
    path = os.path.join(labels_dir, f"labels_{sid}.parquet")
    t = pq.read_table(path, columns=["frame_id", "gate_id", "kpt_idx", "x", "y", "v", "verified",
                                     "range_m_inner", "range_m_outer"]).to_pydict()
    inst = collections.defaultdict(lambda: dict(c={}, pts=[], verified=None, rng=None))
    for f, g, k, x, y, v, ver, ri, ro in zip(*[t[c] for c in ("frame_id", "gate_id", "kpt_idx", "x", "y", "v",
                                                             "verified", "range_m_inner", "range_m_outer")]):
        d = inst[(f, g)]
        d["verified"] = ver
        r = ro if ro is not None and ro == ro else ri
        if r is not None and r == r:
            d["rng"] = r
        if x is not None and y is not None and x == x and y == y:      # NaN, or null in the board-gated sets
            d["pts"].append((x, y))
            if v == 2:
                d["c"][int(k)] = (x, y)
    frames = collections.defaultdict(list)
    for (f, g), d in inst.items():
        if d["pts"]:
            xs, ys = [p[0] for p in d["pts"]], [p[1] for p in d["pts"]]
            d["box"] = (min(xs), min(ys), max(xs), max(ys))
        else:
            d["box"] = None
        frames[f].append(d)
    import hashlib
    with open(path, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    return frames, sha


def load_omega(labels_dir, sid):
    import pyarrow.parquet as pq
    p = os.path.join(labels_dir, f"frames_index_{sid}.parquet")
    if not os.path.exists(p):
        return {}
    t = pq.read_table(p, columns=["frame_id", "gyro_dps"]).to_pydict()
    return dict(zip(t["frame_id"], t["gyro_dps"]))


def load_pred(path):
    import pyarrow.parquet as pq
    cols = ["frame_id", "published", "src", "x1", "y1", "x2", "y2", "uv8", "vis8", "corners4", "slot_set", "range_m", "method"]
    t = pq.read_table(path)
    rows = t.select([c for c in cols if c in t.column_names]).to_pylist()
    ft = pq.read_table(path[:-len(".parquet")] + ".frames.parquet").to_pydict()
    by = collections.defaultdict(list)
    for r in rows:
        if not r["published"]:
            continue
        r["box"] = tuple(TAP_SCALE * r[k] for k in ("x1", "y1", "x2", "y2"))
        cs = {}
        if r["src"] == "v2":
            uv, vis = r.get("uv8") or [], r.get("vis8") or []
            for i in range(min(8, len(vis))):
                if vis[i] == 2 and uv[2 * i] == uv[2 * i]:
                    cs[i] = (uv[2 * i], uv[2 * i + 1])
        else:
            c4, ss = r.get("corners4") or [], r.get("slot_set") or ""
            off = 0 if ss == "inner" else 4 if ss == "outer" else None
            if off is not None:
                for i in range(len(c4) // 2):
                    if c4[2 * i] == c4[2 * i]:
                        cs[off + i] = (c4[2 * i], c4[2 * i + 1])
        r["cs"] = cs
        by[r["frame_id"]].append(r)
    det = dict(zip(ft["frame_id"], ft["det_ms"])) if "det_ms" in ft else {}
    return by, set(ft["frame_id"]), det


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def _inside(p, b):
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def is_far(r):
    return r.get("range_m") is not None and r["range_m"] >= FP_MAX_RANGE_M


def is_nf(r):
    return (r.get("method") or "").startswith(NEAR_FIELD)


def judged(r, near_label):
    """Whether a publication can be called false against the labels at all.
    * Not past the labels' 18 m (is_far): monitored instead as far rows / frame.
    * Not a classical NEAR-FIELD mode (hsv+centroid, hsv+nf-*) where a gate fills the frame -- a label
      at 0-3 m on the frame, or the row's box covering >= 60 % of it -- because there no corner label
      can exist (D-127: post or bar edge to edge). A near-field row anywhere else IS judged.
      Monitored as nf rows / frame."""
    if is_far(r):
        return False
    if is_nf(r):
        b = r["box"]
        cover = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) / FRAME_AREA
        if near_label or cover >= NF_COVER:
            return False
    return True


def overlaps(rb, d):
    lb = d["box"]
    if lb is None:
        return False
    if _iou(rb, lb) >= 0.3:
        return True
    cr = ((rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2)
    cl = ((lb[0] + lb[2]) / 2, (lb[1] + lb[3]) / 2)
    if _inside(cr, lb) and _inside(cl, rb):
        return True
    # a partial label's box is its visible corners only (two corners: a line): two of its corners
    # inside the row's box, padded by max(8 px, 5 % of its side), is the same gate. The pad is
    # measured: on 0133 a classical outer fit sat a few px inside the label's two top corners.
    pad = max(8.0, 0.05 * max(rb[2] - rb[0], rb[3] - rb[1]))
    rp = (rb[0] - pad, rb[1] - pad, rb[2] + pad, rb[3] + pad)
    return sum(_inside(p, rp) for p in d["pts"]) >= 2


class Session:
    def __init__(self, labels_dir, sid):
        self.sid = sid
        self.frames, self.sha = load_labels(labels_dir, sid)
        self.omega = load_omega(labels_dir, sid)

    def records(self, pred_path):
        """{frame: (inst {stratum: np.array(5)}, n_fp, all_labelled, omega_bin)} over the labelled frames
        the adapter processed."""
        by, processed, det = load_pred(pred_path)
        out = {}
        for f, insts in self.frames.items():
            if f not in processed:
                continue
            ob = _bin(self.omega.get(f), OMEGA_BINS)
            preds = by.get(f, [])
            acc = collections.defaultdict(lambda: np.zeros(5))
            for d in insts:
                if d["verified"] not in ACCEPTED or not d["c"]:
                    continue
                ov = [r for r in preds if overlaps(r["box"], d)]
                rb = _bin(d["rng"], RANGE_BINS) if d["rng"] is not None else "unranged"
                for key in ("all", "r:" + str(rb), "w:" + str(ob), "k:" + d["verified"]):
                    a = acc[key]
                    a[K_INST] += 1
                    a[K_HIT] += bool(ov)
                    a[K_COR] += len(d["c"])
                    for k, (x, y) in d["c"].items():
                        best = min((math.hypot(r["cs"][k][0] - x, r["cs"][k][1] - y) for r in ov if k in r["cs"]),
                                   default=math.inf)
                        a[K_C6] += best <= 6.0
                        a[K_C3] += best <= 3.0
            all_lab = all(d["verified"] in ACCEPTED for d in insts)
            near = any(d["rng"] is not None and d["rng"] < NF_NEAR_M for d in insts)
            nfp = 0
            if all_lab:
                nfp = sum(1 for r in preds if judged(r, near) and not any(overlaps(r["box"], d) for d in insts))
            nfar = sum(1 for r in preds if is_far(r))
            nnf = sum(1 for r in preds if is_nf(r))
            out[f] = (dict(acc), nfp, all_lab, ob, nfar, nnf)
        return out, det


def totals(recs, keys):
    """recs: list of per-frame tuples -> ({stratum: np.array(5)}, n_fp {omega or 'all'}, n_alllab {...})."""
    acc = collections.defaultdict(lambda: np.zeros(5))
    fp = collections.Counter()
    nal = collections.Counter()
    for a, nfp, al, ob, nfar, nnf in recs:
        for k, v in a.items():
            acc[k] += v
        fp["far"] += nfar
        fp["nf"] += nnf
        nal["labelled"] += 1
        if al:
            for k in ("all", "w:" + str(ob)):
                fp[k] += nfp
                nal[k] += 1
    return acc, fp, nal


def metrics(acc, fp, nal, key="all"):
    a = acc.get(key)
    fpk = key if key.startswith("w:") else "all"
    fpf = fp[fpk] / nal[fpk] if nal[fpk] else math.nan
    mon = dict(far_per_frame=fp["far"] / nal["labelled"] if nal["labelled"] else math.nan,
               nf_per_frame=fp["nf"] / nal["labelled"] if nal["labelled"] else math.nan)
    if a is None or a[K_INST] == 0:
        return dict(J=math.nan, C6=math.nan, C3=math.nan, IR=math.nan, FP_per_frame=fpf, n_inst=0, n_corner=0, **mon)
    ir = a[K_HIT] / a[K_INST]
    c6 = a[K_C6] / a[K_COR]
    c3 = a[K_C3] / a[K_COR]
    j = c6 + 0.5 * c3 + 0.5 * ir - 100.0 * (fpf if fpf == fpf else 0.0)
    return dict(J=j, C6=c6, C3=c3, IR=ir, FP_per_frame=fpf, n_inst=int(a[K_INST]), n_corner=int(a[K_COR]),
                n_fp=int(fp[fpk]), n_all_labelled=int(nal[fpk]), **mon)


def blocks(per_session):
    """[(sid, block, [frames])] over every session's frames."""
    out = []
    for sid, recs in per_session.items():
        b = collections.defaultdict(list)
        for f in recs:
            b[f // BLOCK].append(f)
        out += [(sid, k, v) for k, v in sorted(b.items())]
    return out


def _sum_blocks(per_session, bl, pick):
    recs = []
    for i in pick:
        sid, _k, fs = bl[i]
        recs += [per_session[sid][f] for f in fs]
    return recs


KEYS = list(["all"] + ["r:" + _bin(lo, RANGE_BINS) for lo, _ in RANGE_BINS] + ["r:unranged"]
        + ["w:" + _bin(lo, OMEGA_BINS) for lo, _ in OMEGA_BINS] + ["k:" + k for k in ACCEPTED])


_WKEYS = ["w:" + _bin(lo, OMEGA_BINS) for lo, _ in OMEGA_BINS]
_FPN = ["far", "nf", "all"] + _WKEYS                 # fp counters
_NALN = ["labelled", "all"] + _WKEYS                 # frame counters
_NA = len(KEYS) * 5


def _block_vectors(per_session, bl):
    """[n_blocks, D]: each block's totals() flattened -- acc per KEYS (5 each), then fp, then nal."""
    V = np.zeros((len(bl), _NA + len(_FPN) + len(_NALN)))
    for i, (sid, _k, fs) in enumerate(bl):
        acc, fp, nal = totals([per_session[sid][f] for f in fs], KEYS)
        for j, k in enumerate(KEYS):
            if k in acc:
                V[i, 5 * j:5 * j + 5] = acc[k]
        V[i, _NA:_NA + len(_FPN)] = [fp[k] for k in _FPN]
        V[i, _NA + len(_FPN):] = [nal[k] for k in _NALN]
    return V


def _boot_matrix(nb, seed):
    """[BOOT, nb] resample counts, drawn exactly as the per-draw loop drew them."""
    rng = np.random.default_rng(seed)
    C = np.zeros((BOOT, nb))
    for i in range(BOOT):
        C[i] = np.bincount(rng.integers(0, nb, nb), minlength=nb)
    return C


def _j_arrays(T, key):
    """J and Jr per row of T ([n, D] totals), as metrics() computes them (nan where it gives nan)."""
    j = KEYS.index(key)
    a = T[:, 5 * j:5 * j + 5]
    fpk = key if key.startswith("w:") else "all"
    fp = T[:, _NA + _FPN.index(fpk)]
    nal = T[:, _NA + len(_FPN) + _NALN.index(fpk)]
    with np.errstate(invalid="ignore", divide="ignore"):
        fpf = np.where(nal > 0, fp / np.where(nal > 0, nal, 1), np.nan)
        ir = a[:, K_HIT] / a[:, K_INST]
        c6 = a[:, K_C6] / a[:, K_COR]
        c3 = a[:, K_C3] / a[:, K_COR]
    jr_ = c6 + 0.5 * c3 + 0.5 * ir
    jj = jr_ - 100.0 * np.nan_to_num(fpf, nan=0.0)
    bad = a[:, K_INST] == 0
    jj[bad] = np.nan
    jr_[bad] = np.nan
    return jj, jr_


def _ci(x):
    x = x[x == x]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (math.nan, math.nan)


def score(per_session, boot=True, seed=0):
    bl = blocks(per_session)
    allrecs = _sum_blocks(per_session, bl, range(len(bl)))
    acc, fp, nal = totals(allrecs, KEYS)
    res = {k: metrics(acc, fp, nal, k) for k in KEYS}
    if boot:
        T = _boot_matrix(len(bl), seed) @ _block_vectors(per_session, bl)
        for k in KEYS:
            res[k]["ci"] = _ci(_j_arrays(T, k)[0])
    return res


def jr(m):
    """J without its FP term: C6 + 0.5 C3 + 0.5 IR."""
    return m["C6"] + 0.5 * m["C3"] + 0.5 * m["IR"]


def diff(base_ps, cand_ps, seed=0, recall=False):
    """Paired: the same blocks for both; dJ per key with its CI (and dJr, J without FP, with recall)."""
    sids = sorted(set(base_ps) & set(cand_ps))
    base_ps = {s: base_ps[s] for s in sids}
    cand_ps = {s: {f: cand_ps[s][f] for f in base_ps[s] if f in cand_ps[s]} for s in sids}
    base_ps = {s: {f: base_ps[s][f] for f in cand_ps[s]} for s in sids}
    bl = blocks(base_ps)
    ab, fb, nb = totals(_sum_blocks(base_ps, bl, range(len(bl))), KEYS)
    ac, fc, nc = totals(_sum_blocks(cand_ps, bl, range(len(bl))), KEYS)
    res = {}
    for k in KEYS:
        mb, mc = metrics(ab, fb, nb, k), metrics(ac, fc, nc, k)
        res[k] = dict(base=mb, cand=mc, dJ=mc["J"] - mb["J"], dJr=jr(mc) - jr(mb))
    # the same resampled blocks for both (the pairing), as one count matrix
    C = _boot_matrix(len(bl), seed)
    T1, T2 = C @ _block_vectors(base_ps, bl), C @ _block_vectors(cand_ps, bl)
    for k in KEYS:
        j1, r1 = _j_arrays(T1, k)
        j2, r2 = _j_arrays(T2, k)
        res[k]["dJ_ci"] = _ci(j2 - j1)
        res[k]["dJr_ci"] = _ci(r2 - r1) if recall else (math.nan, math.nan)
    return res


def read_sessions(path):
    """Sessions TSV: sid, run dir (under flightlogs), drone, first_frame, calibration json, flightlogs root."""
    out = []
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            sid, run, drone, ff, calib, fl = line.rstrip("\n").split("\t")
            out.append(dict(sid=sid, run=run, drone=drone, first_frame=ff, calib=calib, flightlogs=fl))
    return out


def adapter_cmd(ses, out_dir, params_kv):
    cmd = [sys.executable, os.path.join(HERE, "v1pv2_frames.py"), ses["run"], "--out", out_dir,
           "--flightlogs", ses["flightlogs"], "--drone", ses["drone"], "--calib", ses["calib"],
           "--first-frame", str(ses["first_frame"]), "--session-id", ses["sid"], "--mode", "every"]
    for k, v in params_kv:
        cmd += ["--param", f"{k}={v}"]
    return cmd


def pred_path(out_dir, ses):
    return os.path.join(out_dir, os.path.basename(ses["run"].rstrip("/")) + ".parquet")


REPROJ_TOL_TUNABLE = 0.5    # a moved shared threshold: reproj binds at base + 0.5 px (coordinator, 2026-10-10)
REPROJ_MONITOR = 0.1        # rows worsened by more than this: reported, not binding


def containment(base_pq, cand_pq, lab=None):
    """containment.py's pairing, base = A, cand = B, read three ways:
      strict    containment.py's own kinds (reproj at 1e-6): the proof of a PURE ADDITION, the rule
                for arms that leave every shared parameter untouched (chroma, guard fix, pad);
      binding   missing + class + gate + frame_absent, plus reproj only where B's row is worse than
                A's by more than REPROJ_TOL_TUNABLE: the rule for a moved shared threshold;
      worse01   paired rows whose reproj worsened by more than REPROJ_MONITOR (a monitor).
    reproj is the LAST check in containment.check, so a row failing it at 1e-6 failed nothing else and
    the two tolerances are read off the same violations."""
    import containment as C
    ra, _fa = C.read(base_pq)
    rb, fb = C.read(cand_pq)
    res = C.contain(ra, rb, 0.5, b_frames=fb)
    strict = collections.Counter(v["kind"] for v in res["violations"])
    d = [float(v["b"]["reproj_px"]) - float(v["a"]["reproj_px"]) for v in res["violations"] if v["kind"] == "reproj"]
    bind = [v for v in res["violations"] if v["kind"] != "reproj"
            or float(v["b"]["reproj_px"]) - float(v["a"]["reproj_px"]) > REPROJ_TOL_TUNABLE]
    out = dict(strict=dict(strict), binding=len(bind), worse01=int(sum(x > REPROJ_MONITOR for x in d)))
    if lab is not None:
        # the same binding violations, counted only where A's row is a TRUE sighting: on a labelled frame,
        # overlapping an accepted instance. A row on no labelled gate (an FP, the pad, a far gate past
        # the labels) is not a sighting the flight can lose.
        def true_row(r):
            insts = lab.frames.get(r["frame_id"])
            if not insts:
                return None
            box = tuple(TAP_SCALE * float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            return any(d["verified"] in ACCEPTED and overlaps(box, d) for d in insts)
        tr = [true_row(v["a"]) for v in bind]
        out["binding_tp"] = int(sum(t is True for t in tr))
        out["binding_unlabelled_frame"] = int(sum(t is None for t in tr))
        out["binding_labelled_nolabel"] = int(sum(t is False for t in tr))   # clutter, or a gate the labels missed
        out["binding_tp_kinds"] = dict(collections.Counter(v["kind"] for v, t in zip(bind, tr) if t is True))
    return out


MONITOR_BAR = 1.10       # far rows / frame and nf rows / frame: <= 1.1 x the base


def oat(a):
    """One at a time over v3_sweep.points(): each key at default x (1 -/+ delta) on every session, scored
    against the base with the PAIRED block bootstrap (`diff`), containment against the base per session
    (hard constraint 0), the far / nf monitors against their 1.1 x bar, det_ms. Resumable: a config
    already in results.jsonl is skipped. A config's parquets are deleted once it is scored (--keep)."""
    import shutil
    import subprocess
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import v3_sweep as SW
    sessions = read_sessions(a.sessions)
    fixed = _pairs(a.fixed or [])
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(res_path):
        for line in open(res_path):
            r = json.loads(line)
            if not r.get("error"):
                done.add((r["key"], r["value"]))
    base = {}
    for ses in sessions:
        bp = pred_path(os.path.join(a.base, ses["sid"]), ses)
        if not os.path.exists(bp):
            raise SystemExit(f"no base run for {ses['sid']}: {bp}")
        base[ses["sid"]] = bp
    labs = {ses["sid"]: Session(a.labels_dir, ses["sid"]) for ses in sessions}
    base_rec = {sid: labs[sid].records(bp)[0] for sid, bp in base.items()}
    configs = []
    for key, conv, d in SW.points():
        if (a.keys and key not in a.keys) or d is None:
            continue
        for v in SW.moved(conv, d, a.delta):
            v = conv(v) if conv is int else round(float(v), 6)
            if (key, v) not in done:
                configs.append((key, d, v))
    print(f"{len(configs)} configs x {len(sessions)} sessions; {len(done)} already scored", flush=True)
    lock = threading.Lock()
    remaining = {c: len(sessions) for c in configs}

    def run_job(job):
        (key, d, v), ses = job
        out_dir = os.path.join(a.out, f"{key}={v}", ses["sid"])
        os.makedirs(out_dir, exist_ok=True)
        pp = pred_path(out_dir, ses)
        if os.path.exists(pp) and os.path.exists(pp[:-len(".parquet")] + ".json"):
            return 0                 # kept from an earlier, completed run: rescored, not rerun
        with open(out_dir + ".log", "w") as fh:
            return subprocess.run(adapter_cmd(ses, out_dir, list(fixed) + [(key, v)]), stdout=fh,
                                  stderr=subprocess.STDOUT).returncode

    def finish(cfg):
        key, d, v = cfg
        cdir = os.path.join(a.out, f"{key}={v}")
        cand_rec, cont, dets, err = {}, {}, [], None
        for ses in sessions:
            cp = pred_path(os.path.join(cdir, ses["sid"]), ses)
            if not os.path.exists(cp):
                err = f"no output for {ses['sid']}"
                continue
            cand_rec[ses["sid"]], det = labs[ses["sid"]].records(cp)
            dets += [x for x in det.values() if x is not None]
            cont[ses["sid"]] = containment(base[ses["sid"]], cp, labs[ses["sid"]])
        row = dict(key=key, default=d, value=v, error=err)
        if not err:
            dd = diff(base_rec, cand_rec, recall=True)
            b, c = dd["all"]["base"], dd["all"]["cand"]
            row.update(J=c["J"], J_base=b["J"], dJ=dd["all"]["dJ"], dJ_ci=dd["all"]["dJ_ci"],
                       dJr=dd["all"]["dJr"], dJr_ci=dd["all"]["dJr_ci"],
                       parts={k: c[k] for k in ("C6", "C3", "IR", "FP_per_frame", "far_per_frame", "nf_per_frame")},
                       parts_base={k: b[k] for k in ("C6", "C3", "IR", "FP_per_frame", "far_per_frame", "nf_per_frame")},
                       monitors_ok=bool(c["far_per_frame"] <= MONITOR_BAR * b["far_per_frame"]
                                        and c["nf_per_frame"] <= MONITOR_BAR * b["nf_per_frame"]),
                       strata={k: dict(dJ=dd[k]["dJ"], ci=dd[k]["dJ_ci"]) for k in KEYS if k != "all"},
                       containment_rule="binding_tp: missing+class+gate == 0 and reproj <= base + 0.5 px, on A rows "
                                        "overlapping an accepted label instance (coordinator 2026-10-10)",
                       containment=sum(x["binding"] for x in cont.values()),
                       containment_tp=sum(x["binding_tp"] for x in cont.values()),
                       containment_unlabelled_frame=sum(x["binding_unlabelled_frame"] for x in cont.values()),
                       containment_labelled_nolabel=sum(x["binding_labelled_nolabel"] for x in cont.values()),
                       containment_strict=sum(sum(x["strict"].values()) for x in cont.values()),
                       worse01=sum(x["worse01"] for x in cont.values()), containment_by_session=cont,
                       fixed=list(fixed),
                       det_ms=(float(np.median(dets)), float(np.percentile(dets, 99))) if dets else None)
        with lock:
            with open(res_path, "a") as fh:
                fh.write(json.dumps(row, default=float) + "\n")
        if not a.keep and not err:
            shutil.rmtree(cdir, ignore_errors=True)
        print(f"{key}={v}: " + (err or f"dJ {row['dJ']:+.4f} [{row['dJ_ci'][0]:+.4f},{row['dJ_ci'][1]:+.4f}] "
                                       f"dJr {row['dJr']:+.4f} containment {row['containment']} "
                                       f"(on labelled true rows {row['containment_tp']}, strict {row['containment_strict']}, "
                                       f"worse>0.1 {row['worse01']}) "
                                       f"monitors_ok {row['monitors_ok']}"), flush=True)

    jobs = [(c, ses) for c in configs for ses in sessions]
    with ThreadPoolExecutor(a.jobs) as ex, ThreadPoolExecutor(1) as scorer:
        futs = {ex.submit(run_job, j): j for j in jobs}
        pending = []
        for fu in as_completed(futs):
            cfg = futs[fu][0]
            with lock:
                remaining[cfg] -= 1
                last = remaining[cfg] == 0
            if last:
                pending.append(scorer.submit(finish, cfg))
        for p in pending:
            p.result()
    return 0


def table(a):
    """The stage-1 table from an oat results.jsonl, every config (both moves of every key), ranked by
    the LOWER bound of the paired 95 % CI of dJr (J without its FP term), then by dJr. Per config: dJ
    and dJr with their CIs, the containment rule it was judged under and its count (binding:
    missing + class + gate == 0 with reproj above base + 0.5 px, on every flight), rows worsened by
    more than 0.1 px, det_ms p50 / p99 (reported, not ranked), and the three monitors (FP, far and nf
    rows per frame; far and nf bar 1.1 x base). Then the stage-2 candidates: admissible configs whose
    dJr lower bound is > 0. Markdown on stdout."""
    rows = [json.loads(line) for line in open(a.results)]
    rows = [r for r in rows if not r.get("error")]
    if not rows:
        print("no rows")
        return 1
    field = "binding_tp" if a.rule == "tp" else "binding"
    for r in rows:
        r["admissible"] = bool(r["monitors_ok"] and all(x[field] == 0 for x in r["containment_by_session"].values()))
    order = sorted(rows, key=lambda r: (-r["dJr_ci"][0], -r["dJr"]))
    print(f"containment rule: {field} == 0 on every flight ("
          + ("binding violations whose A row is a labelled true sighting" if a.rule == "tp" else
             "missing + class + gate, and reproj above base + 0.5 px, on every published A row") + ")" + chr(10))
    pb = rows[0]["parts_base"]
    fixed = rows[0].get("fixed") or []
    print(f"base: J {rows[0]['J_base']:.4f}, FP {pb['FP_per_frame']:.4f}, far {pb['far_per_frame']:.4f}, "
          f"nf {pb['nf_per_frame']:.4f} per frame" + (f"; fixed {fixed}" if fixed else "") + "\n")
    print("| # | key: default -> value | dJr [95 % CI] | dJ [95 % CI] | binding_tp | binding (all rows) | labelled, no label | unlabelled frame | strict | worse > 0.1 px "
          "| admissible | FP / far / nf per frame | det_ms p50 / p99 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in enumerate(order[:a.top] if a.top else order, 1):
        p = r["parts"]
        bad = [sid for sid, x in r["containment_by_session"].items() if x[field]]
        adm = "yes" if r["admissible"] else ("no: " + (f"{len(bad)} flights" if bad else "monitor"))
        print(f"| {n} | {r['key']}: {r['default']} -> {r['value']} | {r['dJr']:+.4f} [{r['dJr_ci'][0]:+.4f}, {r['dJr_ci'][1]:+.4f}] "
              f"| {r['dJ']:+.4f} [{r['dJ_ci'][0]:+.4f}, {r['dJ_ci'][1]:+.4f}] | {r.get('containment_tp', '-')} | {r['containment']} | {r.get('containment_labelled_nolabel', '-')} | {r.get('containment_unlabelled_frame', '-')} | {r['containment_strict']} "
              f"| {r['worse01']} | {adm} | {p['FP_per_frame']:.4f} / {p['far_per_frame']:.4f} / {p['nf_per_frame']:.4f} "
              f"| {r['det_ms'][0]:.1f} / {r['det_ms'][1]:.1f} |")
    cand = [r for r in order if r["admissible"] and r["dJr_ci"][0] > 0]
    print(f"\n{len(rows)} configs; {sum(r['admissible'] for r in rows)} admissible ({field} 0 on all "
          f"{len(rows[0]['containment_by_session'])} flights, far/nf monitors within 1.1 x base)")
    print("stage-2 candidates (admissible, dJr lower bound > 0): " +
          (", ".join(f"{r['key']}={r['value']} ({r['dJr']:+.4f} [{r['dJr_ci'][0]:+.4f}, {r['dJr_ci'][1]:+.4f}])" for r in cand) or "none"))
    pos = [r for r in order if r["dJr_ci"][0] > 0 and not r["admissible"]]
    if pos:
        print("dJr lower bound > 0 but NOT admissible: " + ", ".join(f"{r['key']}={r['value']} ({field} {sum(x[field] for x in r['containment_by_session'].values())})" for r in pos))
    return 0


def _pairs(items):
    return [tuple(x.split("=", 1)) for x in items]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    s.add_argument("--labels-dir", required=True)
    s.add_argument("--run", nargs="+", required=True, help="SID=ADAPTER.parquet")
    s.add_argument("--per-session", action="store_true")
    o = sp.add_parser("oat")
    o.add_argument("--labels-dir", required=True)
    o.add_argument("--sessions", required=True, help="TSV: sid, run, drone, first_frame, calib, flightlogs")
    o.add_argument("--base", required=True, help="the base adapter runs: BASE/<sid>/<run>.parquet")
    o.add_argument("--out", required=True)
    o.add_argument("--delta", type=float, default=0.2)
    o.add_argument("--jobs", type=int, default=5)
    o.add_argument("--keys", nargs="*")
    o.add_argument("--keep", action="store_true")
    o.add_argument("--fixed", nargs="*", help="K=V params on every config (and expected in the base): an arm")
    t = sp.add_parser("table")
    t.add_argument("results")
    t.add_argument("--top", type=int, default=0, help="rows to print (0 = all)")
    t.add_argument("--rule", choices=("binding", "tp"), default="tp")
    a = ap.parse_args()
    if a.cmd == "table":
        return table(a)
    if a.cmd == "oat":
        return oat(a)
    ps, shas, dets = {}, {}, []
    for sid, path in _pairs(a.run):
        ses = Session(a.labels_dir, sid)
        ps[sid], det = ses.records(path)
        shas[sid] = ses.sha
        dets += [v for v in det.values() if v is not None]
    out = dict(pooled=score(ps), label_sha256=shas,
               det_ms=dict(p50=float(np.median(dets)), p99=float(np.percentile(dets, 99))) if dets else None)
    if a.per_session:
        out["per_session"] = {sid: score({sid: ps[sid]}, boot=False)["all"] for sid in ps}
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
