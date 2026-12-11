#!/usr/bin/env python3
"""Containment: does detector configuration B publish, on every frame, everything the reference A does?

    python3 tools/replay/containment.py A.parquet B.parquet [--iou 0.5] [--out report.md]

A and B are tools/replay/v1pv2_frames.py outputs on the same run (A the reference, V1pV2; B a
candidate -- a V3 configuration, or the learned net routed through the same adapter). The bar is
non-regression, not agreement: B may publish more; it may not publish less, or worse.

Per frame (`frame_id`), A's PUBLISHED sightings are paired one-to-one with B's published sightings
by bounding-box IoU at 1920 px (v1pv2_frames.to_1920 on bbox x1..y2), the highest IoU first, a pair
only above `--iou` (0.5). Then each A sighting must pass, against its partner:

  missing   a partner exists at all (no B blob overlaps it by more than --iou)
  gate      the same map_gate, when both rows have one (a joined run: --replay-dir)
  class     a class at least as strong. The class is read from the adapter's own columns:
              2  range-trusted pose       range_trusted
              1  pose, range not trusted  pose_trusted (v2) or a gate normal (classical: finite nx)
              0  bearing only             everything else
  reproj    reproj_px <= A's + 1e-6, when both have a pose (class >= 1 and a finite reproj_px)

An A sighting on a frame B never processed (B's .frames.parquet, when present) is `frame_absent`.
Every A sighting that fails is one violation, of the first kind it fails in that order.

Report: the violations by kind; per stratum -- A's range (0-3, 3-6, 6-10, 10-15, 15-18, 18-30, 30+
m), the gates A published on that frame (1, 2, 3+), A's verdict (v2's, or `classical`/`partial`);
the first 20 violations with their frame ids; B's extra publications (B rows no A row was paired
with), by map_status when B was joined. Exit 1 on any violation.

ONE REPLAY FOR BOTH (2026-10-10, docs/V3_XRAY.md "Containment against one replay"). `map_gate` is
what the FUSION made of a sighting, not what the detector saw. An arm that publishes more (V3's
x-ray bearings) changes what map_fusion is offered, so its own replay can relabel A's unchanged
sightings -- on gollum_0185 that was 22 `gate` violations for DET_V3_XR_ENABLE and 5 with
DET_V3_XR_GATES, every one a relabelling, and 0 / 0 once both adapters were joined to the OFF
replay. So for the containment check BOTH adapters are joined (--replay-dir) to the SAME replay, the
reference's. The adapter records `replay_dir` in its .json sidecar; when A and B name different
replays this tool refuses (exit 2) unless --different-replays, which keeps the comparison but says
in the report that `gate` is then a fusion difference, not a detector one.
"""
import argparse
import collections
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import v1pv2_frames as V  # noqa: E402

COLS = ("frame_id", "published", "src", "method", "range_m", "x1", "y1", "x2", "y2", "range_trusted",
        "pose_trusted", "nx", "reproj_px", "verdict", "map_gate", "map_status", "out_rank")
KINDS = ("frame_absent", "missing", "gate", "class", "reproj")
RANGE_BINS = ((0, 3), (3, 6), (6, 10), (10, 15), (15, 18), (18, 30), (30, math.inf))
REPROJ_TOL = 1e-6


def strength(r):
    """2 range-trusted pose, 1 pose with the range untrusted, 0 bearing only (module docstring)."""
    if r.get("range_trusted"):
        return 2
    if r.get("pose_trusted") is True:
        return 1
    nx = r.get("nx")
    if r.get("src") != "v2" and nx is not None and nx == nx:
        return 1
    return 0


def has_pose(r):
    rp = r.get("reproj_px")
    return strength(r) >= 1 and rp is not None and rp == rp


def box(r):
    return tuple(V.to_1920(float(r[k])) for k in ("x1", "y1", "x2", "y2"))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def check(ra, rb):
    """The first kind ra fails against its partner rb, or None."""
    ga, gb = ra.get("map_gate") or "", rb.get("map_gate") or ""
    if ga and gb and ga != gb:
        return "gate"
    if strength(rb) < strength(ra):
        return "class"
    if has_pose(ra) and has_pose(rb) and float(rb["reproj_px"]) > float(ra["reproj_px"]) + REPROJ_TOL:
        return "reproj"
    return None


def pair(pa, pb, thr):
    """One-to-one pairs (i, j) of A's and B's rows in one frame, highest IoU first, IoU > thr."""
    ba, bb = [box(r) for r in pa], [box(r) for r in pb]
    cand = sorted(((iou(ba[i], bb[j]), i, j) for i in range(len(pa)) for j in range(len(pb))),
                  key=lambda t: (-t[0], t[1], t[2]))
    used_a, used_b, out = set(), set(), {}
    for v, i, j in cand:
        if v <= thr:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out[i] = (j, v)
    return out


def range_bin(r):
    x = r.get("range_m")
    if x is None or x != x:
        return "nan"
    for lo, hi in RANGE_BINS:
        if lo <= x < hi:
            return f"{lo:g}-{hi:g}" if hi != math.inf else f"{lo:g}+"
    return "nan"


def contain(a_rows, b_rows, thr=0.5, b_frames=None):
    """{violations: [...], extras: [...], counts...} of A against B (rows as dicts)."""
    by_a, by_b = collections.defaultdict(list), collections.defaultdict(list)
    for r in a_rows:
        if r["published"]:
            by_a[r["frame_id"]].append(r)
    for r in b_rows:
        if r["published"]:
            by_b[r["frame_id"]].append(r)
    viol, extras, checked = [], [], 0
    strata = {k: collections.Counter() for k in ("range", "gates", "verdict")}
    totals = {k: collections.Counter() for k in ("range", "gates", "verdict")}
    for f in sorted(by_a):
        pa = sorted(by_a[f], key=lambda r: r.get("out_rank", 0))
        pb = sorted(by_b.get(f, []), key=lambda r: r.get("out_rank", 0))
        ng = "3+" if len(pa) >= 3 else str(len(pa))
        pairs = pair(pa, pb, thr) if pb else {}
        for i, ra in enumerate(pa):
            checked += 1
            st = dict(range=range_bin(ra), gates=ng,
                      verdict=ra.get("verdict") or ("partial" if ra.get("src") == "partial" else "classical"))
            for k, v in st.items():
                totals[k][v] += 1
            if b_frames is not None and f not in b_frames:
                kind = "frame_absent"
                rb, v = None, 0.0
            elif i not in pairs:
                kind, rb, v = "missing", None, 0.0
            else:
                j, v = pairs[i]
                rb = pb[j]
                kind = check(ra, rb)
            if kind is None:
                continue
            viol.append(dict(kind=kind, frame_id=f, a=ra, b=rb, iou=v, **st))
            for k, val in st.items():
                strata[k][val] += 1
        taken = {j for j, _ in pairs.values()}
        extras += [r for j, r in enumerate(pb) if j not in taken]
    for f in sorted(set(by_b) - set(by_a)):
        extras += by_b[f]
    return dict(violations=viol, extras=extras, checked=checked, strata=strata, totals=totals,
                frames_a=len(by_a), frames_b=len(by_b))


def replay_of(path):
    """The replay the adapter joined this parquet to (its sidecar's `replay_dir`), or None."""
    import json
    sc = path[:-len(".parquet")] + ".json"
    try:
        with open(sc, encoding="utf-8") as fh:
            return json.load(fh).get("replay_dir")
    except (OSError, ValueError):
        return None


def read(path):
    pa = V._pyarrow()
    t = pa.parquet.read_table(path)
    cols = [c for c in COLS if c in t.column_names]
    rows = t.select(cols).to_pylist()
    fp = path[:-len(".parquet")] + ".frames.parquet"
    frames = None
    if os.path.exists(fp):
        frames = set(pa.parquet.read_table(fp, columns=["frame_id"]).column("frame_id").to_pylist())
    return rows, frames


def report(res, a_path, b_path, thr):
    v = res["violations"]
    by_kind = collections.Counter(x["kind"] for x in v)
    out = [f"# Containment: {os.path.basename(a_path)} (A, reference) in {os.path.basename(b_path)} (B)", "",
           f"A's published sightings checked: {res['checked']} on {res['frames_a']} frames; IoU > {thr:g} at 1920 px.",
           f"**Violations: {len(v)}** (" + ", ".join(f"{k} {by_kind.get(k, 0)}" for k in KINDS) + ")", "",
           "| stratum | value | A sightings | violations |", "|---|---|---|---|"]
    for k in ("range", "gates", "verdict"):
        for val, n in sorted(res["totals"][k].items(), key=lambda kv: str(kv[0])):
            out.append(f"| {k} | {val} | {n} | {res['strata'][k].get(val, 0)} |")
    out += ["", "First 20 violations:", "", "| kind | frame | A method | A range m | A class | B method | B class | IoU |",
            "|---|---|---|---|---|---|---|---|"]
    for x in v[:20]:
        a, b = x["a"], x["b"]
        out.append(f"| {x['kind']} | {x['frame_id']} | {a['method']} | {a['range_m']:.2f} | {strength(a)} | "
                   f"{b['method'] if b else '-'} | {strength(b) if b else '-'} | {x['iou']:.2f} |")
    ex = res["extras"]
    ms = collections.Counter(r.get("map_status") or "" for r in ex)
    out += ["", f"B's extra publications: {len(ex)}" +
            (" (" + ", ".join(f"{k} {c}" for k, c in ms.most_common()) + ")" if set(ms) != {""} else "")]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", help="write the report here (markdown)")
    ap.add_argument("--different-replays", action="store_true",
                    help="compare even when A and B were joined to different replays (module docstring)")
    a = ap.parse_args()
    rpa, rpb = replay_of(a.a), replay_of(a.b)
    note = None
    if rpa and rpb and rpa != rpb:
        note = (f"A and B were joined to DIFFERENT replays ({rpa} vs {rpb}): a `gate` violation is then "
                f"the fusion relabelling, not the detector. Join both to the reference's replay.")
        if not a.different_replays:
            print("containment: refused -- " + note + " (--different-replays to compare anyway)", file=sys.stderr)
            return 2
    ra, _ = read(a.a)
    rb, fb = read(a.b)
    res = contain(ra, rb, a.iou, b_frames=fb)
    text = report(res, a.a, a.b, a.iou)
    if note:
        text = "**WARNING:** " + note + chr(10) * 2 + text
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return 1 if res["violations"] else 0


if __name__ == "__main__":
    sys.exit(main())
