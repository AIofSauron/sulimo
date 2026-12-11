#!/usr/bin/env python3
"""v3_works_bar.py -- the V3-on-GPU "works" bar (2026-11-16): a CANDIDATE V3 build scored frame by frame against the REFERENCE
(the exact CPU path, v3_cuda 0) on the held-out real logs frodo_0200_auto, gollum_0135_auto, gollum_0127_auto; gollum_0185_auto only when
asked for (--logs, once, read-only: never tuned on).
Offline tool (Python); the detector is the C++ gv2::FrameDriver run by v3_gsc_bench, the class gate_detector_node (vision_node) flies.
The driver is tools/replay/v3_works_bar.sh (one command); this file holds its steps.

  convert  ROWS.jsonl FRAMES_REF.parquet OUTDIR NAME --bundle B.json [--session S]
           v3_gsc_bench --rows (one JSON line a frame, every published sighting of the frame, the fields gate_detector_node copies
           into aigp_msgs/Sighting) -> OUTDIR/NAME.parquet in tools/replay/v1pv2_frames.py's row schema (published rows only, out_rank =
           the node's det index), OUTDIR/NAME.frames.parquet and an empty OUTDIR/NAME.aux_published.npz (bd_arms: no pv6 rows).
           Frame / time mapping: frame_id = the bench's k (camera.mkv decode index, sequential, never seeked), camera_frame and t_cap_s
           from FRAMES_REF (the existing V3 replay's own frames parquet, ~/anygap/real/v3/<log>/<n>.frames.parquet), so the
           fusion replay (run.py read_sightings keys by camera_frame) and the scorers see the same timeline as the batch parquet.
           A timeline may start after the log's first frame (0185: frame 300) or end before its last: the bench's rows outside
           [first, last] of FRAMES_REF are left out (counted in the printout); every frame inside it must have its row.
  score    --ref DIR --cand DIR --logs K,K,K --anygap-tree T [--gate9] [--json OUT] [--changed-max N]
           per log and summed: correct ranged fixes (anygap.py real `valid` rows, per (frame, gate)) gained / lost / net; wrong rows
           the filter receives (anygap `invalid`, fbmsb `wrong`); per-gate longest gap between valid updates while the gate is in
           view, the any-gate worst gap and its count over 0.25 s (anygap `strict`); pose error on matched fixes (V3 rows paired
           across the arms: position m, normal deg; and against the references: anygap err, normal vs the label's); the changed
           verdicts (gained / lost / new wrong / wrong fixed) with their frames.
  sheet    --summary OUT.json --ref DIR --cand DIR --tree REPO --flightlogs FL --bundles B1,B2 --out-dir D [--max 40]
           a 360p contact sheet of the changed-verdict frames: tools/video/render_published.py (real mode, --still-keys), left = the
           reference's V3 rows, right = the candidate's, only the rows the fusion USED (mapgate accepted), no true-corner marks.
           The bench publishes no corners, so each row is drawn as its published pose reprojected through the bundle's lens (the
           gate's inner and outer squares at pos / normal, upright by the replay's attitude; a bearing row faces the camera).

Gate 9 (9t / 9b) is left out of every number here unless --gate9 (the hard rule: never score on gate 9); anygap's own strict
any-gate gap, which counts 9b, is printed beside the gate-9-free one.
"""
import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

CONVERT_VERSION = 1      # bump when convert's output changes: v3_works_bar.sh keys its cached reference on it
THR = 0.25
OUTER_M, INNER_M = 2.69875, 1.4986          # the bundle's corners.outer_m / inner_m
LOGS = ("frodo_0200_auto", "gollum_0135_auto", "gollum_0127_auto")
G9 = ("9", "9t", "9b")


def nrun(K):
    return K.split("_", 1)[1]


# ------------------------------------------------------------------------------------------------ convert ----
def det_cam(bundle):
    d = json.load(open(bundle))["vision"]["detector"]
    K = np.asarray(d["detect"]["K"], float)
    dist = np.asarray(d["detect"]["dist"], float).reshape(-1)
    t = float(d.get("camera_tilt_rad", 0.0))
    off = np.asarray(d["classical"]["cam_off"], float) if d["classical"].get("cam_offset_active", True) else np.zeros(3)
    ct, st = math.cos(t), math.sin(t)
    to_module = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    to_body = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]])
    return K, dist, to_body @ to_module, off


def src_of(m):
    return "v2" if m.startswith("v2") else "partial" if "+partial" in m else "classical"


def convert(a):
    os.makedirs(a.outdir, exist_ok=True)
    Fr = pd.read_parquet(a.frames_ref).sort_values("frame_id")
    cam = dict(zip(Fr.frame_id.astype(int), Fr.camera_frame.astype(int)))
    tcap = dict(zip(Fr.frame_id.astype(int), Fr.t_cap_s.astype(float)))
    _, _, _, off = det_cam(a.bundle)
    sess = a.session or ("wb" + a.name)
    rows, frames = [], []
    nan = float("nan")
    seen = set()
    k_lo, k_hi = min(cam), max(cam)
    outside = 0
    with open(a.rows) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            k = int(r["k"])
            if k < k_lo or k > k_hi:          # before the timeline's first frame or after its last: not scored
                outside += 1
                continue
            seen.add(k)
            if k not in cam:
                raise SystemExit("rows frame %d is not in %s (the bench decoded more frames than the reference timeline)" % (k, a.frames_ref))
            frames.append(dict(session_id=sess, frame_id=k, camera_frame=cam[k], t_cap_s=tcap[k], fed=False, n_published=int(r["n"]),
                               n_classical=-1, n_v2=int(r.get("cands", -1)), n_extra=0, filter_k=-1, det_ms=nan))
            for j, s in enumerate(r["s"]):
                p = np.asarray([nan if v is None else v for v in s["pos"]], float)
                n = np.asarray([nan if v is None else v for v in s["normal"]], float) if s["has_normal"] else np.full(3, nan)
                pc = p - off
                m = str(s["method"])
                bb = s.get("bbox") or [nan] * 4
                cv = s.get("cov") or [None] * 9
                row = dict(session_id=sess, frame_id=k, camera_frame=cam[k], t_cap_s=tcap[k], src=src_of(m), cand_idx=j, published=True,
                           out_rank=j, filter_k=-1, method=m, range_m=float(np.linalg.norm(pc)),
                           az_deg=math.degrees(math.atan2(p[1], p[0])), el_deg=math.degrees(math.atan2(p[2], p[0])),
                           px=p[0], py=p[1], pz=p[2], nx=n[0], ny=n[1], nz=n[2],
                           reproj_px=nan if s["reproj_px"] is None else float(s["reproj_px"]),
                           area_px=nan if s["area_px"] is None else float(s["area_px"]),
                           x1=float(bb[0] if bb[0] is not None else nan), y1=float(bb[1] if bb[1] is not None else nan),
                           x2=float(bb[2] if bb[2] is not None else nan), y2=float(bb[3] if bb[3] is not None else nan),
                           range_trusted=bool(s["range_trusted"]), reliable=True, opening_center=bool(s["opening_center"]),
                           range_sigma_m=nan if s["range_sigma"] is None else float(s["range_sigma"]),
                           verdict=str(s.get("verdict", "")), verdict_reason=str(s.get("verdict_reason", "")),
                           pose_trusted=bool(s.get("pose_trusted", False)), frees_frame=bool(s.get("frees_frame", 0)),
                           has_cov=bool(s.get("has_cov", 0)),
                           uv8_tap=[nan] * 16, corners4=[nan] * 8)
                if row["has_cov"]:
                    c = [nan if v is None else float(v) for v in cv]
                    row.update(cov_xx=c[0], cov_xy=c[1], cov_xz=c[2], cov_yy=c[4], cov_yz=c[5], cov_zz=c[8],
                               cov_normal_sigma=nan if s.get("normal_sigma") is None else float(s["normal_sigma"]))
                rows.append(row)
    if len(seen) != len(cam):
        raise SystemExit("rows cover %d frames, the reference timeline %d: run the bench over the whole log (--start 0 --n 0)" % (len(seen), len(cam)))
    D = pd.DataFrame(rows)
    if "cov_xx" in D:                          # run.py read_sightings uses the cov_* columns only when present (pose_cov on)
        for c in ("cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz", "cov_normal_sigma"):
            D[c] = D[c].astype(float)
    D = D.sort_values(["frame_id", "out_rank"], kind="stable").reset_index(drop=True)
    D.to_parquet(os.path.join(a.outdir, a.name + ".parquet"), index=False)
    pd.DataFrame(frames).sort_values("frame_id").to_parquet(os.path.join(a.outdir, a.name + ".frames.parquet"), index=False)
    np.savez(os.path.join(a.outdir, a.name + ".aux_published.npz"), frame_id=np.zeros(0, int), pub_t=np.zeros((0, 3)))
    print("convert: %d frames, %d published sightings (%d range-trusted) -> %s%s" % (
        len(frames), len(D), int(D.range_trusted.sum()) if len(D) else 0, os.path.join(a.outdir, a.name + ".parquet"),
        "; %d bench frames outside the timeline's %d-%d left out" % (outside, k_lo, k_hi) if outside else ""))


# -------------------------------------------------------------------------------------------------- score ----
def _imports(tree):
    gsc = os.path.join(tree, "tools", "amodal_corners", "gsc")
    for p in (os.path.join(gsc, "fbgate"), os.path.join(gsc, "board"), os.path.join(gsc, "board", "map"), os.path.join(gsc, "anygap")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import fbmsb as S  # noqa: E402
    import anygap as AG  # noqa: E402
    return S, AG


def pct(v, q):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, q)) if len(v) else float("nan")


def load_arm(D, K, gate9):
    n = nrun(K)
    L = os.path.join(D, K)
    A = pd.read_csv(os.path.join(L, "any_X.csv"))
    A["gate"] = A.gate.astype(str)
    if not gate9:
        A = A[~A.gate.isin(G9)]
    V = pd.read_parquet(os.path.join(L, "v3", n + ".parquet"))
    V = V[V.published]
    return dict(any=A, anyj=json.load(open(os.path.join(L, "any.json")))["X"], sb=json.load(open(os.path.join(L, "sb.json")))["X"],
                sbi=json.load(open(os.path.join(L, "sbi.json")))["X"], v3=V, rows=os.path.join(L, "rows.jsonl"), rep=os.path.join(L, "rep"))


def keyset(df):
    return set(zip(df.frame.astype(int), df.gate.astype(str)))


def rows_identical(pa, pb):
    A = {}
    for ln in open(pa):
        if ln.strip():
            A[int(json.loads(ln)["k"])] = ln.strip()
    same = diff = 0
    dk = []
    for ln in open(pb):
        if ln.strip():
            k = int(json.loads(ln)["k"])
            if A.get(k) == ln.strip():
                same += 1
            else:
                diff += 1
                dk.append(k)
    return same, diff, dk


def angle_deg(u, v):
    """the angle between two normals, sign-free (atan2 of |u x v| and |u . v|: exactly 0 for equal vectors)"""
    u, v = np.asarray(u, float), np.asarray(v, float)
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(u, v))), abs(float(u @ v))))


def pair_rows(Vr, Vc):
    """V3 range-trusted published rows of each frame paired across the arms: nearest position, < 0.5 m (gates are >= 2.7 m apart)"""
    out = []
    gr = {int(f): g for f, g in Vr[Vr.range_trusted].groupby("frame_id")}
    gc = {int(f): g for f, g in Vc[Vc.range_trusted].groupby("frame_id")}
    for f in sorted(set(gr) & set(gc)):
        a, b = gr[f], gc[f]
        P, Q = a[["px", "py", "pz"]].to_numpy(float), b[["px", "py", "pz"]].to_numpy(float)
        Na, Nb = a[["nx", "ny", "nz"]].to_numpy(float), b[["nx", "ny", "nz"]].to_numpy(float)
        d = np.linalg.norm(P[:, None] - Q[None], axis=2)
        used_a, used_b = set(), set()
        for i, j in sorted(np.ndindex(*d.shape), key=lambda ij: d[ij]):
            if d[i, j] > 0.5:
                break
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            ang = float("nan")
            if np.isfinite(Na[i]).all() and np.isfinite(Nb[j]).all():
                ang = angle_deg(Na[i], Nb[j])
            out.append(dict(frame=f, dpos=float(d[i, j]), dnorm=ang, pr=P[i], pc=Q[j], nr=Na[i], nc=Nb[j]))
    return out


def ref_normals(S, K, rep_dir, calib):
    """{frame: [(gate, centre_body, normal_body)]} from the references (mapdata.load_run), body frame of the flown tilt, as anygap"""
    cal = json.load(open(calib))
    tilt = S.flown_tilt(rep_dir, float(cal.get("camera_tilt_deg", 0.0)))
    B, lever = S.BA.cv_to_body(dict(camera_tilt_deg=tilt, camera_offset_body_m=list(cal.get("camera_offset_body_m", [0, 0, 0]))))
    P = S.MD.load_run(K)
    out = {}
    for f, d in P.items():
        for g, v in d.items():
            R, t = np.asarray(v["R"], float), np.asarray(v["t"], float)
            out.setdefault(int(f), []).append((str(g), B @ t + lever, [B @ R[:, i] for i in range(3)]))
    return out


def normal_vs_ref(V, refs, axis, gate9):
    """per range-trusted V3 row with a normal: (frame, gate, deg) against the nearest reference centre (< 0.5 m)"""
    out = {}
    for r in V[V.range_trusted].itertuples():
        n = np.array([r.nx, r.ny, r.nz], float)
        if not np.isfinite(n).all():
            continue
        best = None
        for g, c, ax in refs.get(int(r.frame_id), []):
            if not gate9 and g in G9:
                continue
            d = float(np.linalg.norm(c - [r.px, r.py, r.pz]))
            if d < 0.5 and (best is None or d < best[0]):
                best = (d, g, ax[axis])
        if best is not None:
            out[(int(r.frame_id), best[1])] = angle_deg(n, best[2])
    return out


def per_gate_gaps(A, refs_t, w0, w1):
    """per gate: the longest gap between valid updates while the gate is in view (its references <= 10 m, split into episodes where
    consecutive references are > 1 s apart), each episode's ends counted as updates' bounds (anygap.gaps)"""
    out = {}
    for g, ts in refs_t.items():
        ts = np.sort(ts[(ts > w0) & (ts < w1)])
        if len(ts) < 2:
            continue
        cut = np.nonzero(np.diff(ts) > 1.0)[0]
        eps = np.split(ts, cut + 1)
        tv = A[(A.gate == g) & A.valid].t.to_numpy(float)
        worst, nover, span = 0.0, 0, 0.0
        for e in eps:
            if len(e) < 2:
                continue
            v = tv[(tv > e[0]) & (tv < e[-1])]
            pts = np.unique(np.r_[e[0], v, e[-1]])
            d = np.diff(pts)
            worst = max(worst, float(d.max()))
            nover += int((d > THR).sum())
            span += float(e[-1] - e[0])
        out[g] = dict(worst=round(worst, 3), n_over=nover, span=round(span, 2))
    return out


def score(a):
    S, AG = _imports(a.anygap_tree)
    logs = a.logs.split(",")
    calib = dict(zip(logs, a.calibs.split(",")))
    frames = dict(zip(logs, a.frames.split(",")))
    out = dict(ref=a.ref, cand=a.cand, gate9=bool(a.gate9), logs={}, sums={})
    axis = None
    for K in logs:
        R, C = load_arm(a.ref, K, a.gate9), load_arm(a.cand, K, a.gate9)
        Ar, Ac = R["any"], C["any"]
        vr, vc = keyset(Ar[Ar.valid]), keyset(Ac[Ac.valid])
        wr, wc = keyset(Ar[Ar.judged & ~Ar.valid]), keyset(Ac[Ac.judged & ~Ac.valid])
        # the any-gate gap, gate 9 out (anygap.gaps on the gate-9-free valid rows, anygap's own window)
        w0, w1 = R["anyj"]["window"]
        gr, gc = AG.gaps(Ar[Ar.valid].t.values, w0, w1), AG.gaps(Ac[Ac.valid].t.values, *C["anyj"]["window"])
        # per gate, while in view
        F = pd.read_parquet(frames[K])
        tc = dict(zip(F.frame_id.astype(int), F.t_cap_s.astype(float)))
        P = S.MD.load_run(K)
        rt = {}
        for f, d in P.items():
            for g, v in d.items():
                if int(f) in tc and np.linalg.norm(v["t"]) <= 10.0 and (a.gate9 or str(g) not in G9):
                    rt.setdefault(str(g), []).append(tc[int(f)])
        rt = {g: np.asarray(v, float) for g, v in rt.items()}
        pg_r, pg_c = per_gate_gaps(Ar, rt, w0, w1), per_gate_gaps(Ac, rt, w0, w1)
        # pose: V3 rows paired across the arms
        pairs = pair_rows(R["v3"], C["v3"])
        dpos = [p["dpos"] for p in pairs]
        dnor = [p["dnorm"] for p in pairs]
        nz = [p for p in pairs if p["dpos"] > 0 or (p["dnorm"] == p["dnorm"] and p["dnorm"] > 0)]
        # pose vs the references: anygap's err on the (frame, gate) both arms fused and judged
        jr = Ar[Ar.judged].drop_duplicates(["frame", "gate"]).set_index(["frame", "gate"]).err
        jc = Ac[Ac.judged].drop_duplicates(["frame", "gate"]).set_index(["frame", "gate"]).err
        both = jr.index.intersection(jc.index)
        er, ec = jr.loc[both].to_numpy(float), jc.loc[both].to_numpy(float)
        refs = ref_normals(S, K, R["rep"], calib[K])
        if axis is None:                       # which label axis is the gate normal: the one the reference arm agrees with
            meds = [np.nanmedian(list(normal_vs_ref(R["v3"], refs, ax, a.gate9).values()) or [np.nan]) for ax in range(3)]
            axis = int(np.nanargmin(meds))
            out["label_normal_axis"] = dict(axis=axis, median_deg_by_axis=[round(float(m), 2) for m in meds])
        nr, nc = normal_vs_ref(R["v3"], refs, axis, a.gate9), normal_vs_ref(C["v3"], refs, axis, a.gate9)
        nb = sorted(set(nr) & set(nc))
        same, diff, dk = rows_identical(R["rows"], C["rows"]) if os.path.exists(R["rows"]) and os.path.exists(C["rows"]) else (0, 0, [])
        src_r = Ar[Ar.valid].drop_duplicates(["frame", "gate"]).groupby("src").size().to_dict()
        src_c = Ac[Ac.valid].drop_duplicates(["frame", "gate"]).groupby("src").size().to_dict()
        L = dict(
            rows=dict(frames_identical=same, frames_differ=diff),
            fixes=dict(ref=len(vr), cand=len(vc), gained=len(vc - vr), lost=len(vr - vc), net=len(vc) - len(vr), ref_by_src=src_r, cand_by_src=src_c),
            wrong=dict(ref=len(wr), cand=len(wc), new=len(wc - wr), fixed=len(wr - wc),
                       sb_ref=int(R["sb"]["wrong"]["wrong"]), sb_cand=int(C["sb"]["wrong"]["wrong"]),
                       sbi_ref=int(R["sbi"]["wrong"]["wrong"]), sbi_cand=int(C["sbi"]["wrong"]["wrong"]),
                       anygap_invalid_ref=int(R["anyj"]["invalid"]), anygap_invalid_cand=int(C["anyj"]["invalid"])),
            gap=dict(ref=dict(worst=gr["worst"], n_over=gr["n_over"]), cand=dict(worst=gc["worst"], n_over=gc["n_over"]),
                     anygap_ref=dict(worst=R["anyj"]["strict"]["worst"], n_over=R["anyj"]["strict"]["n_over"]),
                     anygap_cand=dict(worst=C["anyj"]["strict"]["worst"], n_over=C["anyj"]["strict"]["n_over"]),
                     per_gate={g: dict(ref=pg_r.get(g), cand=pg_c.get(g)) for g in sorted(set(pg_r) | set(pg_c), key=lambda s: (len(s), s))}),
            pose=dict(n_pairs=len(pairs), n_pairs_moved=len(nz),
                      unpaired_ref=int(R["v3"].range_trusted.sum()) - len(pairs), unpaired_cand=int(C["v3"].range_trusted.sum()) - len(pairs), dpos_med=pct(dpos, 50), dpos_p90=pct(dpos, 90), dpos_max=pct(dpos, 100),
                      dnorm_med=pct(dnor, 50), dnorm_p90=pct(dnor, 90), dnorm_max=pct(dnor, 100),
                      moved_dpos_med=pct([p["dpos"] for p in nz], 50), moved_dpos_p90=pct([p["dpos"] for p in nz], 90),
                      moved_dnorm_med=pct([p["dnorm"] for p in nz], 50), moved_dnorm_p90=pct([p["dnorm"] for p in nz], 90),
                      truth_n=int(len(both)), truth_err_ref_med=pct(er, 50), truth_err_ref_p90=pct(er, 90),
                      truth_err_cand_med=pct(ec, 50), truth_err_cand_p90=pct(ec, 90),
                      truth_derr_med=pct(np.abs(ec - er), 50), truth_derr_p90=pct(np.abs(ec - er), 90),
                      truth_normal_n=len(nb), truth_normal_ref_med=pct([nr[k] for k in nb], 50), truth_normal_ref_p90=pct([nr[k] for k in nb], 90),
                      truth_normal_cand_med=pct([nc[k] for k in nb], 50), truth_normal_cand_p90=pct([nc[k] for k in nb], 90)),
            fused=dict(sb_ref=[R["sb"]["fixed"]["med"], R["sb"]["fixed"]["p90"]], sb_cand=[C["sb"]["fixed"]["med"], C["sb"]["fixed"]["p90"]],
                       sbi_ref=[R["sbi"]["fixed"]["med"], R["sbi"]["fixed"]["p90"]], sbi_cand=[C["sbi"]["fixed"]["med"], C["sbi"]["fixed"]["p90"]]),
        )
        tmap = dict(zip(zip(Ar.frame.astype(int), Ar.gate), Ar.t))
        tmap.update(dict(zip(zip(Ac.frame.astype(int), Ac.gate), Ac.t)))
        er_map = {k: float(v) for k, v in jr.items()}
        ec_map = {k: float(v) for k, v in jc.items()}
        ch = []
        for kind, ks in (("lost", vr - vc), ("new_wrong", wc - wr), ("gained", vc - vr), ("wrong_fixed", wr - wc)):
            for (f, g) in sorted(ks):
                ch.append(dict(kind=kind, frame=int(f), gate=g, t=float(tmap.get((f, g), float("nan"))),
                               err_ref=er_map.get((f, g)), err_cand=ec_map.get((f, g))))
        L["changed"] = ch
        L["rows_differ_frames"] = dk[:2000]
        out["logs"][K] = L
    # sums
    sm = dict(fixes={}, wrong={})
    for k in ("ref", "cand", "gained", "lost", "net"):
        sm["fixes"][k] = sum(out["logs"][K]["fixes"][k] for K in logs)
    for k in ("ref", "cand", "new", "fixed", "sb_ref", "sb_cand", "sbi_ref", "sbi_cand"):
        sm["wrong"][k] = sum(out["logs"][K]["wrong"][k] for K in logs)
    sm["gap_n_over"] = dict(ref=sum(out["logs"][K]["gap"]["ref"]["n_over"] for K in logs), cand=sum(out["logs"][K]["gap"]["cand"]["n_over"] for K in logs))
    sm["rows"] = dict(frames_identical=sum(out["logs"][K]["rows"]["frames_identical"] for K in logs),
                      frames_differ=sum(out["logs"][K]["rows"]["frames_differ"] for K in logs))
    sm["changed"] = {kd: sum(1 for K in logs for c in out["logs"][K]["changed"] if c["kind"] == kd) for kd in ("gained", "lost", "new_wrong", "wrong_fixed")}
    out["sums"] = sm
    out["verdict"] = verdict(out, logs)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, default=float)
    print_table(out, logs, a.changed_max)


def verdict(o, logs):
    """the bar (brief 2026-11-16 "works"): no net loss of correct fixes, no more wrong rows, per-gate gaps not worse (one camera frame of
    jitter, 0.034 s), any-gate worst not worse and no more gaps over 0.25 s, pose on matched fixes within 1 cm / 0.2 deg (median and p90)"""
    s = o["sums"]
    chk = dict(fixes_no_net_loss=s["fixes"]["net"] >= 0, wrong_not_more=s["wrong"]["cand"] <= s["wrong"]["ref"] and s["wrong"]["sb_cand"] <= s["wrong"]["sb_ref"])
    g_ok, a_ok, p_ok = True, True, True
    for K in logs:
        L = o["logs"][K]
        for g, v in L["gap"]["per_gate"].items():
            if v["ref"] and v["cand"] and v["cand"]["worst"] > v["ref"]["worst"] + 0.034:
                g_ok = False
        if L["gap"]["cand"]["worst"] > L["gap"]["ref"]["worst"] + 0.034 or L["gap"]["cand"]["n_over"] > L["gap"]["ref"]["n_over"]:
            a_ok = False
        p = L["pose"]
        for k, lim in (("dpos_med", 0.01), ("dpos_p90", 0.01), ("dnorm_med", 0.2), ("dnorm_p90", 0.2)):
            if p[k] == p[k] and p[k] > lim:
                p_ok = False
    chk.update(per_gate_gap_not_worse=g_ok, any_gate_gap_not_worse=a_ok, pose_within_1cm_0p2deg=p_ok)
    chk["PASS"] = all(chk.values())
    return chk


def f3(x, d=3):
    return "nan" if x is None or x != x else ("%." + str(d) + "f") % x


def print_table(o, logs, nmax):
    print("V3 works bar: candidate %s vs reference %s%s" % (o["cand"], o["ref"], "" if o["gate9"] else "   (gate 9 left out)"))
    hdr = "%-17s %9s %9s %9s %9s %9s" % ("", "ref", "cand", "gained", "lost", "net")
    print("\n1. correct ranged fixes (anygap valid, per frame and gate)\n" + hdr)
    for K in logs + ["SUM"]:
        x = o["sums"]["fixes"] if K == "SUM" else o["logs"][K]["fixes"]
        print("%-17s %9d %9d %9d %9d %+9d" % (K, x["ref"], x["cand"], x["gained"], x["lost"], x["net"]))
    print("\n2. wrong rows the filter receives (anygap judged & not valid | fbmsb wrong, sb / interp)")
    print("%-17s %9s %9s %9s %9s   %13s %13s" % ("", "ref", "cand", "new", "fixed", "sb ref/cand", "interp r/c"))
    for K in logs + ["SUM"]:
        x = o["sums"]["wrong"] if K == "SUM" else o["logs"][K]["wrong"]
        print("%-17s %9d %9d %9d %9d   %6d/%-6d %6d/%-6d" % (K, x["ref"], x["cand"], x["new"], x["fixed"], x["sb_ref"], x["sb_cand"], x["sbi_ref"], x["sbi_cand"]))
    print("\n3. gaps between valid updates (s): any-gate worst and count > 0.25 s (anygap strict incl. 9b in brackets); per gate while in view")
    for K in logs:
        G = o["logs"][K]["gap"]
        print("%-17s any-gate  ref %s (n>0.25 %d)  cand %s (n>0.25 %d)   [anygap: ref %s/%d cand %s/%d]" % (
            K, f3(G["ref"]["worst"]), G["ref"]["n_over"], f3(G["cand"]["worst"]), G["cand"]["n_over"],
            f3(G["anygap_ref"]["worst"]), G["anygap_ref"]["n_over"], f3(G["anygap_cand"]["worst"]), G["anygap_cand"]["n_over"]))
        cells = []
        for g, v in G["per_gate"].items():
            r, c = v["ref"] or {}, v["cand"] or {}
            flag = "*" if (r and c and c["worst"] > r["worst"] + 0.034) else ""
            cells.append("%s %s/%s%s" % (g, f3(r.get("worst"), 2), f3(c.get("worst"), 2), flag))
        print("%-17s per gate ref/cand: %s" % ("", ", ".join(cells)))
    print("\n4. pose on matched fixes: V3 rows paired across the arms (|dpos| m, normal deg) and against the references (anygap err m, normal deg)")
    for K in logs:
        p = o["logs"][K]["pose"]
        print("%-17s pairs %d (moved %d; ranged rows unpaired ref %d cand %d): dpos med %s p90 %s max %s | dnormal med %s p90 %s max %s" % (
            K, p["n_pairs"], p["n_pairs_moved"], p["unpaired_ref"], p["unpaired_cand"], f3(p["dpos_med"], 4), f3(p["dpos_p90"], 4), f3(p["dpos_max"], 4),
            f3(p["dnorm_med"]), f3(p["dnorm_p90"]), f3(p["dnorm_max"])))
        print("%-17s vs truth (n %d): err ref %s / %s  cand %s / %s (med / p90)  |derr| %s / %s;  normal (n %d) ref %s / %s  cand %s / %s" % (
            "", p["truth_n"], f3(p["truth_err_ref_med"], 4), f3(p["truth_err_ref_p90"], 4), f3(p["truth_err_cand_med"], 4),
            f3(p["truth_err_cand_p90"], 4), f3(p["truth_derr_med"], 4), f3(p["truth_derr_p90"], 4), p["truth_normal_n"],
            f3(p["truth_normal_ref_med"], 2), f3(p["truth_normal_ref_p90"], 2), f3(p["truth_normal_cand_med"], 2), f3(p["truth_normal_cand_p90"], 2)))
        fz = o["logs"][K]["fused"]
        print("%-17s fused (fbmsb fixed med / p90): sb ref %s / %s cand %s / %s; interp ref %s / %s cand %s / %s" % (
            "", *(f3(x, 4) for x in fz["sb_ref"] + fz["sb_cand"] + fz["sbi_ref"] + fz["sbi_cand"])))
    print("\n5. changed verdicts (frame, gate): %s;  frames whose V3 rows differ at all: %d of %d" % (
        o["sums"]["changed"], o["sums"]["rows"]["frames_differ"], o["sums"]["rows"]["frames_differ"] + o["sums"]["rows"]["frames_identical"]))
    for K in logs:
        ch = o["logs"][K]["changed"]
        for c in ch[:nmax]:
            print("   %-17s %-11s frame %5d gate %-3s t %8.3f  err ref %s cand %s" % (K, c["kind"], c["frame"], c["gate"], c["t"], f3(c["err_ref"]), f3(c["err_cand"])))
        if len(ch) > nmax:
            print("   %-17s ... %d more (JSON)" % (K, len(ch) - nmax))
    print("\nbar: %s" % json.dumps(o["verdict"]))


# -------------------------------------------------------------------------------------------------- sheet ----
def rwb(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def project8(p_body, n_body, down_body, K, dist, B, off):
    """the gate's inner + outer squares (TL TR BR BL each) at the published pose, in tap pixels (NaN behind the camera)"""
    import cv2
    c = B.T @ (np.asarray(p_body, float) - off)
    if not np.isfinite(c).all() or c[2] <= 0.05:
        return [float("nan")] * 16
    n = B.T @ np.asarray(n_body, float) if n_body is not None and np.isfinite(n_body).all() else -c / np.linalg.norm(c)
    n = n / np.linalg.norm(n)
    v = B.T @ np.asarray(down_body, float)
    up = v - (v @ n) * n
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]) - n[1] * n
    up /= np.linalg.norm(up)
    side = np.cross(up, n)
    P = []
    for h in (INNER_M / 2, OUTER_M / 2):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            P.append(c + h * (sx * side + sy * up))
    P = np.asarray(P)
    if (P[:, 2] <= 0.05).any():
        return [float("nan")] * 16
    uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)
    return [float(x) for x in uv.reshape(-1)]


def used_rows(S, V, rep):
    """the V3 rows the fusion USED: each mapgate accepted row matched to the frame's row of the same method nearest in azimuth /
    elevation (the fused row is after map_point and the retilt to the flown camera tilt, so up to a few degrees away)"""
    mg = S.load_csv(rep, "mapgate")
    mg = mg[mg.accepted > 0]
    F = V.groupby("t_cap_s")
    tk = np.array(sorted(F.groups))
    keep = []
    for r in mg.itertuples():
        if not len(tk):
            break
        j = int(np.clip(np.searchsorted(tk, float(r.t_cap)), 1, len(tk) - 1))
        j = j if abs(tk[j] - r.t_cap) < abs(tk[j - 1] - r.t_cap) else j - 1
        if abs(tk[j] - r.t_cap) > 0.002:
            continue
        g = F.get_group(tk[j])
        g = g[g.method.astype(str) == str(r.method)]
        if not len(g):
            continue
        d = np.hypot(g.az_deg - r.az_deg, g.el_deg - r.el_deg)
        if float(d.min()) < 12.0:                      # the fused row is retilted to the flown tilt (gollum: a few degrees)
            keep.append(int(d.idxmin()))
    return V.loc[sorted(set(keep))]


def sheet(a):
    import cv2
    S, _ = _imports(a.anygap_tree)
    o = json.load(open(a.summary))
    logs = list(o["logs"])
    bundles = dict(zip(logs, a.bundles.split(",")))
    os.makedirs(a.out_dir, exist_ok=True)
    order = {"lost": 0, "new_wrong": 1, "gained": 2, "wrong_fixed": 3}
    tiles = []
    for K in logs:
        ch = sorted(o["logs"][K]["changed"], key=lambda c: (order[c["kind"]], c["frame"]))
        if not ch:
            continue
        per = max(1, a.max // len(logs))
        ch = ch[:per] if sum(len(o["logs"][x]["changed"]) for x in logs) > a.max else ch
        keys = sorted({c["frame"] for c in ch})
        Kc, dist, B, off = det_cam(bundles[K])
        wd = os.path.join(a.out_dir, K)
        os.makedirs(wd, exist_ok=True)
        n = nrun(K)
        for arm, D in (("ref", a.ref), ("cand", a.cand)):
            V = pd.read_parquet(os.path.join(D, K, "v3", n + ".parquet"))
            V = V[V.published].copy()
            rep = os.path.join(D, K, "rep")
            U = used_rows(S, V, rep)
            U = U[U.frame_id.isin(keys)].copy()
            e = S.load_csv(rep, "est")
            et = e.t_ns.values * 1e-9
            E = np.radians(e[["roll_deg", "pitch_deg", "yaw_deg"]].to_numpy(float))
            uv = []
            for r in U.itertuples():
                jj = int(np.clip(np.searchsorted(et, r.t_cap_s), 0, len(et) - 1))
                down = rwb(E[jj, 0], E[jj, 1], 0.0).T @ np.array([0.0, 0.0, 1.0])   # world down in the body (yaw does not matter)
                nb = np.array([r.nx, r.ny, r.nz], float) if bool(r.range_trusted) else None
                uv.append(project8([r.px, r.py, r.pz], nb, down, Kc, dist, B, off))
            U["uv8_tap"] = uv
            U.to_parquet(os.path.join(wd, "%s.parquet" % arm), index=False)
            Fr = pd.read_parquet(os.path.join(D, K, "v3", n + ".frames.parquet"))
            Fr.to_parquet(os.path.join(wd, "%s.frames.parquet" % arm), index=False)
        z = os.path.join(wd, "aux_empty.npz")
        e0 = np.zeros((0,))
        np.savez(z, frame_id=e0.astype(int), score=e0, t_cam=np.zeros((0, 3)), rel_sigma=e0, head_t=np.zeros((0, 3)), head_sig=np.zeros((0, 3)),
                 head_R=np.zeros((0, 3, 3)), corners_tap=np.zeros((0, 8, 2)), flag=np.zeros((0, 8), bool))
        d_, r_ = K.split("_", 1)
        cmd = [sys.executable, os.path.join(a.tree, "tools", "video", "render_published.py"), os.path.join(a.flightlogs, d_, r_), os.path.join(wd, "x.mp4"),
               "--v3", os.path.join(wd, "ref.parquet"), "--ml", os.path.join(wd, "cand.parquet"), "--aux-npz", z, "--tree", a.tree,
               "--still-keys", ",".join(str(k) for k in keys), "--stills-prefix", os.path.join(wd, "st"),
               "--v3-title", "REFERENCE: " + a.ref_label, "--ml-title", "CANDIDATE: " + a.cand_label, "--run-label", K]
        cal = a.calibrations.split(",")[logs.index(K)] if a.calibrations else ""
        if cal:
            cmd += ["--calibration", cal]
        r = subprocess.run(cmd, capture_output=True, text=True)
        open(os.path.join(wd, "render.log"), "w").write(r.stdout + r.stderr)
        if r.returncode != 0:
            print("render_published failed for %s (see %s)" % (K, os.path.join(wd, "render.log")))
            continue
        byf = {}                                  # one tile per frame, every changed verdict of it in the caption
        for c in ch:
            byf.setdefault(c["frame"], []).append(c)
        for f, cs in byf.items():
            p = os.path.join(wd, "st_k%d.png" % f)
            if os.path.exists(p):
                tiles.append((p, "%s  frame %d:  " % (K, f) + ";  ".join("gate %s %s (err ref %s cand %s)" % (
                    c["gate"], c["kind"].upper(), f3(c["err_ref"]), f3(c["err_cand"])) for c in cs)))
    if not tiles:
        print("sheet: no changed-verdict frames")
        return
    pages, per_page = [], a.cols * a.rows
    for i in range(0, len(tiles), per_page):
        imgs = []
        for p, cap in tiles[i:i + per_page]:
            im = cv2.imread(p)
            bar = np.full((28, im.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, cap, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
            imgs.append(np.vstack([bar, im]))
        h, w = imgs[0].shape[:2]
        while len(imgs) % a.cols:
            imgs.append(np.full((h, w, 3), 255, np.uint8))
        grid = np.vstack([np.hstack(imgs[j:j + a.cols]) for j in range(0, len(imgs), a.cols)])
        top = np.full((30, grid.shape[1], 3), 235, np.uint8)
        cv2.putText(top, "V3 works bar: left = reference, right = candidate; drawn = V3 rows the fusion accepted, as their published pose "
                    "reprojected (green ranged, purple bearing); on the right, yellow = a corner the reference lacks; GSC rows not drawn",
                    (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        grid = np.vstack([top, grid])
        p = os.path.join(a.out_dir, "sheet_%02d.jpg" % (len(pages) + 1))
        cv2.imwrite(p, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        pages.append(p)
    print("sheet: %d tiles (360p each: left reference, right candidate; outline = the fused row's published pose reprojected, green ranged, "
          "purple bearing; yellow = a candidate corner the reference lacks) -> %s" % (len(tiles), ", ".join(pages)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("rows")
    c.add_argument("frames_ref")
    c.add_argument("outdir")
    c.add_argument("name")
    c.add_argument("--bundle", required=True)
    c.add_argument("--session")
    s = sub.add_parser("score")
    s.add_argument("--ref", required=True)
    s.add_argument("--cand", required=True)
    s.add_argument("--logs", default=",".join(LOGS))
    s.add_argument("--calibs", required=True, help="per log, the calibration anygap was given (comma list in --logs order)")
    s.add_argument("--frames", required=True, help="per log, the frames parquet anygap was given (comma list)")
    s.add_argument("--anygap-tree", required=True)
    s.add_argument("--gate9", action="store_true")
    s.add_argument("--json")
    s.add_argument("--changed-max", type=int, default=25)
    h = sub.add_parser("sheet")
    h.add_argument("--summary", required=True)
    h.add_argument("--ref", required=True)
    h.add_argument("--cand", required=True)
    h.add_argument("--tree", required=True)
    h.add_argument("--anygap-tree", required=True)
    h.add_argument("--flightlogs", required=True)
    h.add_argument("--bundles", required=True)
    h.add_argument("--calibrations", default="")
    h.add_argument("--out-dir", required=True)
    h.add_argument("--ref-label", default="reference")
    h.add_argument("--cand-label", default="candidate")
    h.add_argument("--max", type=int, default=40)
    h.add_argument("--cols", type=int, default=2)
    h.add_argument("--rows", type=int, default=4)
    a = ap.parse_args()
    dict(convert=convert, score=score, sheet=sheet)[a.cmd](a)


if __name__ == "__main__":
    main()
