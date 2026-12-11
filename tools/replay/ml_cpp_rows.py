#!/usr/bin/env python3
"""ml_cpp_rows.py -- the C++ learned detector's rows (ml_detector_run, JSON lines) beside the Python detector's, for the fusion replay and
the per-frame comparison. An OFFLINE tool: the live path is C++ (ros2_ws/src/aigp_nodes/src/ml_detector_node, ml_detector_run).

    convert  RUN.jsonl REF.parquet OUTDIR [--session ID]
        OUTDIR/<name>.parquet (+ .frames.parquet, .json, .aux_published.npz copied from REF's): the v1pv2_frames.py row schema,
        one published row per C++ sighting, the frames of REF that RUN covers. bd_arms.py / gsc_fpm.py / gsc_replay.py take it as they
        take REF, so the C++ detector runs through the same fusion replay and the same scorers as the Python one.
    diff     RUN.jsonl REF.parquet [--json OUT]
        per frame: the published rows of the two detectors matched by bearing and range; counts, the matched rows' position and
        covariance deltas, the rows only one of them published (with the frame, the method and why when REF says: localize_reason,
        verdict).

Frames are the video's FILE frames (frame_id of the parquet); ml_detector_run counts them from 0 in decode order.
"""
import argparse
import json
import math
import os
import shutil
import sys

import numpy as np
import pandas as pd


def read_jsonl(path):
    meta, frames = None, []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            o = json.loads(line)
            if i == 0 and "k" not in o:
                meta = o
                continue
            frames.append(o)
    return meta, frames


def nan(x):
    return float("nan") if x is None else float(x)


def convert(run_path, ref_path, outdir, session=None):
    meta, frames = read_jsonl(run_path)
    ref = pd.read_parquet(ref_path)
    base = ref_path[:-len(".parquet")]
    rf = pd.read_parquet(base + ".frames.parquet")
    have = {int(o["k"]): o for o in frames}
    rf = rf[rf.frame_id.isin(list(have))].reset_index(drop=True)
    tcap = dict(zip(rf.frame_id.astype(int), rf.t_cap_s))
    cam = dict(zip(rf.frame_id.astype(int), rf.camera_frame)) if "camera_frame" in rf else {}
    sess = session or str(ref.session_id.iloc[0])
    rows = []
    for k in sorted(have):
        if k not in tcap:
            continue
        for i, s in enumerate(have[k]["rows"]):
            px, py, pz = (nan(v) for v in s["pos"])
            n = [nan(v) for v in s["normal"]] if s["has_normal"] else [float("nan")] * 3
            c = [nan(v) for v in s["cov"]] if s["has_cov"] else [float("nan")] * 9
            r = math.sqrt(px * px + py * py + pz * pz)
            bb = [nan(v) for v in s["bbox"]]
            rows.append(dict(
                session_id=sess, frame_id=k, camera_frame=int(cam.get(k, k)), t_cap_s=float(tcap[k]), src="v2", cand_idx=i,
                published=True, out_rank=i, filter_k=0, method=s["method"], range_m=r,
                az_deg=math.degrees(math.atan2(py, px)), el_deg=math.degrees(math.atan2(pz, px)),
                px=px, py=py, pz=pz, nx=n[0], ny=n[1], nz=n[2], reproj_px=nan(s["reproj_px"]), area_px=nan(s["area_px"]),
                x1=bb[0], y1=bb[1], x2=bb[2], y2=bb[3], range_trusted=bool(s["range_trusted"]), reliable=bool(s["range_trusted"]),
                opening_center=bool(s["opening_center"]), range_sigma_m=nan(s["range_sigma"]),
                cov_xx=c[0], cov_xy=c[1], cov_xz=c[2], cov_yy=c[4], cov_yz=c[5], cov_zz=c[8],
                cov_normal_sigma=nan(s["normal_sigma"]) if s["has_cov"] else float("nan"),
                verdict=s.get("verdict", ""), verdict_reason=s.get("verdict_reason") or None, pose_trusted=bool(s.get("pose_trusted", 0))))
    D = pd.DataFrame(rows)
    out = pd.DataFrame({c: pd.Series(dtype=ref[c].dtype) for c in ref.columns})
    for c in ref.columns:
        if c in D:
            out[c] = D[c].astype(ref[c].dtype) if ref[c].dtype != object else D[c]
        else:
            fill = {"bool": False, "int64": -1, "float64": float("nan")}.get(str(ref[c].dtype), None)
            out[c] = [fill] * len(D)
    for c in ("map_status", "map_gate", "map_join", "slot_set", "verdict", "src8", "gc_reasons"):
        if c in out and out[c].dtype == object and c not in D:
            out[c] = [""] * len(D) if c not in ("src8", "gc_reasons") else [None] * len(D)
    os.makedirs(outdir, exist_ok=True)
    name = os.path.basename(base)
    out.to_parquet(os.path.join(outdir, name + ".parquet"))
    rf.to_parquet(os.path.join(outdir, name + ".frames.parquet"))
    for ext in (".aux_published.npz",):
        if os.path.exists(base + ext):
            shutil.copy(base + ext, os.path.join(outdir, name + ext))
    side = {}
    if os.path.exists(base + ".json"):
        side = json.load(open(base + ".json"))
    side.update(detector="ml_detector_run (C++)", cpp_engine=(meta or {}).get("engine"), cpp_frames=len(have))
    json.dump(side, open(os.path.join(outdir, name + ".json"), "w"), indent=1, default=str)
    print("converted %d frames, %d rows -> %s" % (len(rf), len(out), outdir))


def pub_rows(df):
    d = df[df.published]
    return {int(k): g.reset_index(drop=True) for k, g in d.groupby("frame_id")}


def match(cr, pr, tol_deg=1.5):
    """greedy matching of the C++ rows (dict list) to the reference rows (DataFrame) by bearing, nearest first"""
    pairs, used = [], set()
    cand = []
    for i, c in enumerate(cr):
        for j in range(len(pr)):
            dd = math.hypot(c["az"] - pr.az_deg[j], c["el"] - pr.el_deg[j])
            if dd <= tol_deg:
                cand.append((dd, i, j))
    cand.sort()
    ui, uj = set(), set()
    for dd, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i), uj.add(j)
        pairs.append((i, j))
    return pairs, [i for i in range(len(cr)) if i not in ui], [j for j in range(len(pr)) if j not in uj]


def diff(run_path, ref_path, json_out=None, verbose=True):
    meta, frames = read_jsonl(run_path)
    ref = pd.read_parquet(ref_path)
    P = pub_rows(ref)
    base = ref_path[:-len(".parquet")]
    allref = {int(k): g.reset_index(drop=True) for k, g in ref.groupby("frame_id")}
    st = dict(frames=0, same_count=0, rows_cpp=0, rows_py=0, matched=0, method_diff=0, trusted_flip=0)
    dpos, drng, dcov = [], [], []
    only_cpp, only_py, flips = [], [], []
    for o in frames:
        k = int(o["k"])
        st["frames"] += 1
        cr = []
        for s in o["rows"]:
            px, py, pz = (nan(v) for v in s["pos"])
            cr.append(dict(az=math.degrees(math.atan2(py, px)), el=math.degrees(math.atan2(pz, px)), p=np.array([px, py, pz]),
                           method=s["method"], rt=bool(s["range_trusted"]), score=nan(s.get("score")),
                           cov=[nan(v) for v in s["cov"]] if s["has_cov"] else None))
        pr = P.get(k, ref.iloc[0:0].reset_index(drop=True))
        st["rows_cpp"] += len(cr)
        st["rows_py"] += len(pr)
        st["same_count"] += int(len(cr) == len(pr))
        pairs, oc, op = match(cr, pr)
        for i, j in pairs:
            st["matched"] += 1
            c = cr[i]
            dpos.append(float(np.linalg.norm(c["p"] - np.array([pr.px[j], pr.py[j], pr.pz[j]]))))
            drng.append(float(np.linalg.norm(c["p"]) - pr.range_m[j]))
            if c["method"] != pr.method[j]:
                st["method_diff"] += 1
            if c["rt"] != bool(pr.range_trusted[j]):
                st["trusted_flip"] += 1
                flips.append((k, c["method"], pr.method[j], c["rt"], bool(pr.range_trusted[j])))
            if c["cov"] is not None and np.isfinite(pr.cov_xx[j]):
                dcov.append(abs(c["cov"][0] - pr.cov_xx[j]) / max(pr.cov_xx[j], 1e-12))
        for i in oc:
            only_cpp.append((k, cr[i]["method"], round(float(np.linalg.norm(cr[i]["p"])), 2), cr[i]["rt"], cr[i]["score"]))
        for j in op:
            why = ""
            a = allref.get(k)
            if a is not None:
                # the unpublished candidate at that bearing, with the reference's reason
                m = a[(~a.published) & a.az_deg.notna()]
                for _, r in m.iterrows():
                    if math.hypot(r.az_deg - pr.az_deg[j], r.el_deg - pr.el_deg[j]) < 1.5:
                        why = "%s %s" % (r.localize_reason, r.verdict)
                        break
            only_py.append((k, pr.method[j], round(float(pr.range_m[j]), 2), bool(pr.range_trusted[j]), why))
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")
    res = dict(st, pos_delta_m=dict(p50=q(dpos, 50), p90=q(dpos, 90), p99=q(dpos, 99), max=max(dpos) if dpos else float("nan")),
               range_delta_m=dict(p50=q(np.abs(drng), 50), p90=q(np.abs(drng), 90), max=max(np.abs(drng)) if drng else float("nan")),
               cov_xx_rel_delta=dict(p50=q(dcov, 50), p90=q(dcov, 90), max=max(dcov) if dcov else float("nan")),
               only_cpp=len(only_cpp), only_py=len(only_py))
    if verbose:
        print(json.dumps(res, indent=1))
        print("rows only in C++ (frame, method, range, ranged, score):", only_cpp[:40])
        print("rows only in Python (frame, method, range, ranged, why):", only_py[:40])
        print("range-trust flips (frame, cpp method, py method, cpp ranged, py ranged):", flips[:40])
    if json_out:
        json.dump(dict(summary=res, only_cpp=only_cpp, only_py=only_py, flips=flips), open(json_out, "w"), indent=1, default=str)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("run")
    c.add_argument("ref")
    c.add_argument("outdir")
    c.add_argument("--session")
    d = sub.add_parser("diff")
    d.add_argument("run")
    d.add_argument("ref")
    d.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "convert":
        convert(a.run, a.ref, a.outdir, a.session)
    else:
        diff(a.run, a.ref, a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
