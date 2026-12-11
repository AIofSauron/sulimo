#!/usr/bin/env python3
"""v3_rows_compare.py -- V3's published sightings, frame by frame, from two runs of v3_gsc_bench --rows (e.g. --v3-cuda 0 against 1).

    python3 tools/replay/v3_rows_compare.py A.jsonl B.jsonl [--tol-m 1e-9] [--show 10] [--json OUT.json]

Each line of a rows file is one frame: {"k": file index, "n": sightings, "cands": v2 candidates, "s": [sighting, ...]}, every
number at 17 significant digits (ros2_ws/src/aigp_nodes/src/v3_gsc_bench.cpp put_sighting). A frame is IDENTICAL when its two
lines are equal as text, i.e. bit for bit. For the others it reports what differs: the number of sightings, the range-trusted
(ranged) ones, the methods, and the largest position / normal / sigma difference between sightings paired in order.

Exit status 0 when every common frame is identical (or, with --tol-m, when every difference is within the tolerance on positions
and no frame changes its sightings' count, ranged flags or methods), 1 otherwise. Offline tool (Python): the bench is C++.
"""
import argparse
import json
import math
import sys


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            out[int(r["k"])] = (ln, r)
    return out


def dist(a, b):
    if a is None or b is None or any(x is None for x in a) or any(x is None for x in b):
        return 0.0 if a == b else math.inf
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol-m", type=float, default=0.0, help="pass when positions agree within this (m) and the structure is equal")
    ap.add_argument("--show", type=int, default=10, help="print this many differing frames")
    ap.add_argument("--json", default="", help="write the summary here")
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    common = sorted(set(A) & set(B))
    ident = 0
    struct_diff = []          # count / ranged / method changes
    num_diff = []             # same structure, numbers differ
    max_dp = max_dn = max_ds = 0.0
    ranged_a = ranged_b = 0
    for k in common:
        la, ra = A[k]
        lb, rb = B[k]
        sa, sb = ra["s"], rb["s"]
        ranged_a += sum(s["range_trusted"] for s in sa)
        ranged_b += sum(s["range_trusted"] for s in sb)
        if la == lb:
            ident += 1
            continue
        key = lambda ss: [(s["method"], s["range_trusted"], s["has_normal"]) for s in ss]  # noqa: E731
        if key(sa) != key(sb):
            struct_diff.append((k, key(sa), key(sb)))
            continue
        dp = max((dist(x["pos"], y["pos"]) for x, y in zip(sa, sb)), default=0.0)
        dn = max((dist(x["normal"], y["normal"]) for x, y in zip(sa, sb)), default=0.0)
        ds = max((abs((x["range_sigma"] or 0) - (y["range_sigma"] or 0)) for x, y in zip(sa, sb)), default=0.0)
        max_dp, max_dn, max_ds = max(max_dp, dp), max(max_dn, dn), max(max_ds, ds)
        num_diff.append((k, dp, dn, ds))
    print(f"frames: {len(A)} / {len(B)}, common {len(common)}; identical {ident}; same structure, numbers differ {len(num_diff)}; "
          f"structure differs {len(struct_diff)}")
    print(f"ranged sightings: {ranged_a} / {ranged_b}; largest |d pos| {max_dp:.3g} m, |d normal| {max_dn:.3g}, |d sigma| {max_ds:.3g} m")
    for k, ka, kb in struct_diff[: a.show]:
        print(f"  frame {k}: {ka}  vs  {kb}")
    for k, dp, dn, ds in sorted(num_diff, key=lambda x: -x[1])[: a.show]:
        print(f"  frame {k}: |d pos| {dp:.3g} m  |d normal| {dn:.3g}  |d sigma| {ds:.3g}")
    ok = (ident == len(common)) if a.tol_m <= 0 else (not struct_diff and max_dp <= a.tol_m)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(dict(frames_a=len(A), frames_b=len(B), common=len(common), identical=ident, numbers_differ=len(num_diff),
                           structure_differs=len(struct_diff), ranged_a=ranged_a, ranged_b=ranged_b, max_dpos_m=max_dp,
                           max_dnormal=max_dn, max_dsigma_m=max_ds, tol_m=a.tol_m, ok=ok,
                           structure_frames=[k for k, _, _ in struct_diff]), f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
