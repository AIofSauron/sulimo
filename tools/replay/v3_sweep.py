#!/usr/bin/env python3
"""C-A2 sweep harness for the V3 detector: run the adapter on a frame list with a parameter dict, and
score it per stratum against positives (docs/V3_XRAY.md "Sweep harness").

    python3 tools/replay/v3_sweep.py score  --base BASE.parquet --cand CAND.parquet
    python3 tools/replay/v3_sweep.py oat    RUN --replay-dir OFF_REPLAY --frames-fed F.csv \\
            --frame-range LO:HI --out DIR [--delta 0.2] [--jobs 4] [--mode every]

THE SCORE, per stratum (the positive's range: 0-6, 6-10, 10-18, 18+ m) and over all:

    J = C6 + 0.5 C3 + 0.5 IR - 100 FP/frame

  IR   instance recall: positives with a published partner (bbox IoU > 0.5 at 1920 px)
  C6   corner recall at 6 px: of the positives' measured corners (v2 uv8 at vis 2, classical corners4),
       the share whose partner has the same corner within 6 px; C3 the same at 3 px
  FP   published rows that are false positives, per frame (in a stratum: the FP rows of that range)

POSITIVES AND FP UNTIL LABELS EXIST (the proxies): the positives are the BASE run's published rows
the OFF replay's fusion called `matched` or `bearing`; a candidate row is FP when its IoU partner
among the base's published rows is one the fusion called `no_match`, or when it has no partner there
at all (a new publication the proxy cannot vouch for -- conservative). The base is the adapter with
every tunable at its default, on the same frames, joined to the OFF replay. With labels, `positives()`
and `is_fp()` are the two functions to replace.

CONFIDENCE: block bootstrap over 30-frame blocks (consecutive file frames), 1000 resamples, 2.5/97.5 %.

HARD CONSTRAINTS (reported per run, never folded into J): containment against the base = 0
(tools/replay/containment.py's rule, against the same replay), and latency: the adapter's per-frame
`det_ms` median and p99 against the base's. The detection budget is 0 in every run here
(DET_V2_BUDGET_MS=0), so a slow configuration shows as latency instead of as a truncated frame.

`oat`: one-at-a-time over flight_client/v3_tune.py's TUNABLES and EXISTING: each at its default x
(1 - delta) and x (1 + delta) (an integer moves at least 1), one adapter run each; sensitivity =
max |J - J_base| over the two. No Optuna (not yet).
"""
import argparse
import collections
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "flight_client"))

import containment as C  # noqa: E402
import v1pv2_frames as V  # noqa: E402

STRATA = ((0, 6), (6, 10), (10, 18), (18, math.inf))
BLOCK = 30
BOOT = 1000
POS_STATUS = ("matched", "bearing")
COLS = ("frame_id", "published", "src", "method", "range_m", "x1", "y1", "x2", "y2", "uv8", "vis8", "corners4",
        "map_status", "range_trusted", "pose_trusted", "nx", "reproj_px", "map_gate", "verdict", "out_rank")


def read(path):
    pa = V._pyarrow()
    t = pa.parquet.read_table(path)
    rows = t.select([c for c in COLS if c in t.column_names]).to_pylist()
    fp = path[:-len(".parquet")] + ".frames.parquet"
    ft = pa.parquet.read_table(fp)
    frames = ft.column("frame_id").to_pylist()
    det = ft.column("det_ms").to_pylist() if "det_ms" in ft.column_names else []
    return rows, frames, det


def stratum(r):
    x = r.get("range_m")
    if x is None or x != x:
        return "nan"
    for lo, hi in STRATA:
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}" if hi != math.inf else f"{lo:g}+"
    return "nan"


def corners(r):
    """The row's measured corners at 1920 px: v2 uv8 where vis8 == 2, classical corners4."""
    out = []
    if r.get("src") == "v2":
        uv, vis = r.get("uv8") or [], r.get("vis8") or []
        for i in range(min(8, len(vis))):
            if vis[i] == 2 and uv[2 * i] == uv[2 * i]:
                out.append((i, uv[2 * i], uv[2 * i + 1]))
    else:
        c4 = r.get("corners4") or []
        for i in range(len(c4) // 2):
            if c4[2 * i] == c4[2 * i]:
                out.append((i, c4[2 * i], c4[2 * i + 1]))
    return out


def positives(base_rows):
    return [r for r in base_rows if r["published"] and r.get("map_status") in POS_STATUS]


def by_frame(rows):
    d = collections.defaultdict(list)
    for r in rows:
        if r["published"]:
            d[r["frame_id"]].append(r)
    return d


def best(r, others):
    b, bv = None, 0.5
    for o in others:
        v = C.iou(C.box(r), C.box(o))
        if v > bv:
            b, bv = o, v
    return b


def is_fp(r, base_pub_frame):
    p = best(r, base_pub_frame)
    return p is None or p.get("map_status") == "no_match"


def per_frame(base_rows, cand_rows, frames):
    """{frame: per-stratum counters}, the unit the bootstrap resamples."""
    bp, cp = by_frame(base_rows), by_frame(cand_rows)
    pos = collections.defaultdict(list)
    for r in positives(base_rows):
        pos[r["frame_id"]].append(r)
    out = {}
    for f in frames:
        c = collections.defaultdict(lambda: np.zeros(5))     # n_pos, hit, n_corner, c6, c3
        for p in pos.get(f, []):
            st = stratum(p)
            q = best(p, cp.get(f, []))
            pc = corners(p)
            acc = c[st]
            acc[0] += 1
            acc[2] += len(pc)
            if q is not None:
                acc[1] += 1
                qc = {i: (x, y) for i, x, y in corners(q)} if q.get("src") == p.get("src") else {}
                for i, x, y in pc:
                    if i in qc:
                        d = math.hypot(qc[i][0] - x, qc[i][1] - y)
                        acc[3] += d <= 6.0
                        acc[4] += d <= 3.0
        fp = collections.Counter(stratum(r) for r in cp.get(f, []) if is_fp(r, bp.get(f, [])))
        out[f] = (dict(c), fp)
    return out


def j_of(pf, frames, st=None):
    n = np.zeros(5)
    fp = 0
    for f in frames:
        acc, nfp = pf[f]
        fp += sum(nfp.values()) if st is None else nfp.get(st, 0)
        for k, v in acc.items():
            if st is None or k == st:
                n += v
    if n[0] == 0:
        return math.nan, {}
    ir = n[1] / n[0]
    c6 = n[3] / n[2] if n[2] else ir
    c3 = n[4] / n[2] if n[2] else ir
    fpf = fp / max(1, len(frames))
    return c6 + 0.5 * c3 + 0.5 * ir - 100.0 * fpf, dict(C6=c6, C3=c3, IR=ir, FP_per_frame=fpf, n_pos=int(n[0]))


def bootstrap(pf, frames, st=None, seed=0):
    rng = np.random.default_rng(seed)
    fr = sorted(frames)
    blocks = collections.defaultdict(list)
    for f in fr:
        blocks[f // BLOCK].append(f)
    keys = sorted(blocks)
    js = []
    for _ in range(BOOT):
        pick = rng.choice(len(keys), len(keys), replace=True)
        sample = [f for i in pick for f in blocks[keys[i]]]
        j, _x = j_of(pf, sample, st)
        if j == j:
            js.append(j)
    return (float(np.percentile(js, 2.5)), float(np.percentile(js, 97.5))) if js else (math.nan, math.nan)


def score(base_path, cand_path, boot=True):
    br, bf, bdet = read(base_path)
    cr, cf, cdet = read(cand_path)
    frames = sorted(set(bf) & set(cf))
    pf = per_frame(br, cr, frames)
    out = {}
    for st in [None] + [stratum(dict(range_m=lo)) for lo, _ in STRATA]:
        j, parts = j_of(pf, frames, st)
        ci = bootstrap(pf, frames, st) if boot else (math.nan, math.nan)
        out[st or "all"] = dict(J=j, ci=ci, **parts)
    cres = C.contain(br, cr, 0.5, b_frames=set(cf))
    out["containment"] = len(cres["violations"])
    out["containment_by_kind"] = dict(collections.Counter(v["kind"] for v in cres["violations"]))
    lat = lambda d: (float(np.median(d)), float(np.percentile(d, 99))) if d else (math.nan, math.nan)
    out["det_ms_base"], out["det_ms"] = lat(bdet), lat(cdet)
    out["frames"] = len(frames)
    return out


# ------------------------------------------------------------------ one-at-a-time ------
def points():
    import params
    import v3_tune as T
    out = []
    for key, _st, _f, conv, d, _cpp in T.TUNABLES:
        out.append((key, conv, d))
    for key, _st, conv in T.EXISTING:
        out.append((key, conv, params.get(key)))
    return out


def moved(conv, d, delta):
    if conv is int:
        step = max(1, int(round(abs(d) * delta)))
        return [d - step, d + step]
    return [d * (1 - delta), d * (1 + delta)]


def adapter(run, out, params_kv, a):
    cmd = [sys.executable, os.path.join(HERE, "v1pv2_frames.py"), run, "--out", out, "--mode", a.mode,
           "--replay-dir", a.replay_dir, "--frame-range", a.frame_range, "--param", "DET_V2_BUDGET_MS=0"]
    if a.frames_fed:
        cmd += ["--frames-fed", a.frames_fed]
    for k, v in params_kv:
        cmd += ["--param", f"{k}={v}"]
    log = out + ".log"
    with open(log, "w") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    pq = os.path.join(out, os.path.basename(V.resolve_run(run, None).rstrip("/")) + ".parquet")
    return pq if os.path.exists(pq) else None, rc


def oat(a):
    os.makedirs(a.out, exist_ok=True)
    base, rc = adapter(a.run, os.path.join(a.out, "base"), [], a)
    if base is None:
        raise SystemExit(f"base adapter run failed (exit {rc}); see {a.out}/base.log")
    j0 = score(base, base, boot=False)["all"]["J"]
    jobs = []
    for key, conv, d in points():
        if d is None:
            continue
        for v in moved(conv, d, a.delta):
            v = conv(v) if conv is int else round(float(v), 6)
            jobs.append((key, d, v))

    def one(job):
        key, d, v = job
        tag = f"{key}={v}"
        pq, rc = adapter(a.run, os.path.join(a.out, tag), [(key, v)], a)
        if pq is None:
            return dict(key=key, default=d, value=v, error=f"exit {rc}")
        s = score(base, pq, boot=True)
        return dict(key=key, default=d, value=v, J=s["all"]["J"], ci=s["all"]["ci"], dJ=s["all"]["J"] - j0,
                    containment=s["containment"], det_ms=s["det_ms"], det_ms_base=s["det_ms_base"],
                    strata={k: s[k]["J"] for k in s if k not in ("all", "containment", "containment_by_kind",
                                                                 "det_ms", "det_ms_base", "frames")})
    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, jobs))
    with open(os.path.join(a.out, "oat.json"), "w") as fh:
        json.dump(dict(J_base=j0, delta=a.delta, frame_range=a.frame_range, results=res), fh, indent=1)
    sens = collections.defaultdict(float)
    for r in res:
        if "dJ" in r and r["dJ"] == r["dJ"]:
            sens[r["key"]] = max(sens[r["key"]], abs(r["dJ"]))
    rank = sorted(sens.items(), key=lambda kv: -kv[1])
    print(f"J_base {j0:.4f} on {a.frame_range}; delta {a.delta}")
    for k, s in rank:
        rr = [r for r in res if r["key"] == k]
        print(f"{k:38s} {s:.4f}  " + "  ".join(
            f"{r['value']}: J {r['J']:.4f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] cont {r['containment']} "
            f"det {r['det_ms'][0]:.1f}/{r['det_ms'][1]:.1f}" for r in rr if "J" in r))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("score")
    s.add_argument("--base", required=True)
    s.add_argument("--cand", required=True)
    o = sp.add_parser("oat")
    o.add_argument("run")
    o.add_argument("--replay-dir", required=True)
    o.add_argument("--frames-fed")
    o.add_argument("--frame-range", required=True)
    o.add_argument("--out", required=True)
    o.add_argument("--delta", type=float, default=0.2)
    o.add_argument("--jobs", type=int, default=4)
    o.add_argument("--mode", choices=("every", "schedule"), default="every")
    a = ap.parse_args()
    if a.cmd == "score":
        print(json.dumps(score(a.base, a.cand), indent=1, default=str))
        return 0
    return oat(a)


if __name__ == "__main__":
    sys.exit(main())
