#!/usr/bin/env python3
"""ml_gsc_combined_check.py -- two gsc_dump files (gsc_node / ml_gsc_node `gsc_dump:=`) compared frame by frame: does ml_gsc's one-process
form (ml_gsc_combined:=true) give the same main-net sightings and the same GSC rows as the two-process graph on the same replay?

    python3 -s tools/ros2/ml_gsc_combined_check.py A.jsonl B.jsonl [--tol-m 0.005] [--tol-stamp-us 10] [--json OUT.json]

A dump has one line per main-net frame GSC received ("k": "main": the frame's sightings) and one per frame GSC solved ("k": "gsc": every
instance's row fields before the cascade rule, the kept rows, has_main, fresh). Frames are matched by capture stamp (the same capture: within --tol-stamp-us,
default 10 us; a 1 ms window pairs neighbouring captures of a burst). Only frames both runs processed are compared, and the counts of the others are reported (a real-time replay
drops frames by freshness; replay.launch.py time_scale:=0.2 makes both process every frame). Each run maps the recording onto its own
session clock, so B's stamps are first shifted by the constant offset that lines the two runs' frames up.

  main      per common frame: the same sightings (method, range_trusted, frees_frame) in the same order; the largest position difference
  gsc       per common frame: the same instances (member, k, alias, method) before the rule; the same cascade verdict (has_main, the
            main net's ranged / freed counts) and the same kept rows; fresh; the largest position / range-sigma difference
  published the rows that reached the fusion (kept and fresh): frames and rows in each, identical or not

Exit 0 when every common frame matches (positions within --tol-m), else 1. Offline tooling (Python); the nodes are C++.
"""
import argparse
import bisect
import json
import math
import sys


def load(path):
    main, gsc = {}, {}
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except ValueError:
                continue                    # a line cut by the end of the run
            (main if r["k"] == "main" else gsc)[int(r["stamp_ns"])] = r
    return main, gsc


def session_offset(a, b):
    """B's session clock minus A's (ns): each run maps the recording onto its own session (replay.launch.py's t_start), so the same
    capture has stamps a constant apart. The mode of the pairwise differences of the first frames, to 0.1 ms."""
    ka, kb = sorted(a)[:60], sorted(b)
    if not ka or not kb:
        return 0
    from collections import Counter
    c = Counter(round((y - x) / 1e5) for x in ka for y in kb)
    best = c.most_common(1)[0][0]
    diffs = [y - x for x in ka for y in kb if round((y - x) / 1e5) == best]
    return int(sorted(diffs)[len(diffs) // 2])


def match(a, b, off=0, tol_ns=10000):
    """pairs (ka, kb) of stamps within tol_ns (B's moved by -off), each used once"""
    kb = sorted(b)
    out = []
    for k in sorted(a):                     # the nearest, and only the same capture: a recording can hold captures 0.35 ms apart, and
                                            # which of a burst the mkv source hands out depends on its poll timing
        i = bisect.bisect_left(kb, k + off)
        c = [j for j in (i - 1, i) if 0 <= j < len(kb)]
        if c:
            j = min(c, key=lambda j: abs(kb[j] - off - k))
            if abs(kb[j] - off - k) <= tol_ns:
                out.append((k, kb[j]))
    return out


def dpos(p, q):
    if p is None or q is None:
        return 0.0 if p is q else math.inf
    return max(abs(x - y) if (x is not None and y is not None) else (0.0 if x is y else math.inf) for x, y in zip(p, q))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol-m", type=float, default=0.005, help="position tolerance (FP16 noise), m")
    ap.add_argument("--tol-stamp-us", type=float, default=10.0, help="the same capture: stamps within this after the session shift, us "
                    "(the two runs' stamps of one capture agree to the ns; captures can be 0.35 ms apart)")
    ap.add_argument("--json")
    ap.add_argument("--show", type=int, default=8, help="differing frames printed")
    o = ap.parse_args()
    ma, ga = load(o.a)
    mb, gb = load(o.b)
    rep = {"a": o.a, "b": o.b, "tol_m": o.tol_m, "tol_stamp_us": o.tol_stamp_us}
    tol_ns = int(o.tol_stamp_us * 1e3)
    ok = True
    off = session_offset(ma, mb) if ma and mb else session_offset(ga, gb)
    rep["session_offset_s"] = off * 1e-9
    print(f"B's session clock is {off * 1e-9:.6f} s from A's (the same captures matched after that shift)")

    # ---- the main net's frames
    pm = match(ma, mb, off, tol_ns)
    m_same = m_struct = m_exact = 0
    m_dmax = 0.0
    m_bad = []
    for ka, kb in pm:
        sa, sb = ma[ka]["s"], mb[kb]["s"]
        key = lambda s: [(x["method"], x["rt"], x["ff"]) for x in s]  # noqa: E731
        if key(sa) != key(sb):
            m_bad.append((ka, "structure", key(sa), key(sb)))
            continue
        m_struct += 1
        d = max([dpos(x["pos"], y["pos"]) for x, y in zip(sa, sb)] + [0.0])
        m_dmax = max(m_dmax, d)
        m_exact += d == 0.0
        if d <= o.tol_m:
            m_same += 1
        else:
            m_bad.append((ka, "pos %.4f m" % d, None, None))
    rep["main"] = dict(frames_a=len(ma), frames_b=len(mb), common=len(pm), same=m_same, bit_identical=m_exact, same_structure=m_struct, max_pos_diff_m=m_dmax,
                       sightings_a=sum(len(ma[k]["s"]) for k, _ in pm), sightings_b=sum(len(mb[k]["s"]) for _, k in pm))
    ok &= m_same == len(pm)

    # ---- GSC's solved frames
    pg = match(ga, gb, off, tol_ns)
    # a frame the main net took in one run and not in the other (its newest-frame rule: timing) changes GSC's cascade verdict there by
    # construction: those frames are counted apart, not compared
    sma, smb = sorted(ma), sorted(mb)

    def has(ks, k):
        i = bisect.bisect_left(ks, k)
        return any(0 <= j < len(ks) and abs(ks[j] - k) <= tol_ns for j in (i - 1, i))
    skipped = [(ka, kb) for ka, kb in pg if has(sma, ka) != has(smb, kb)]
    pg = [(ka, kb) for ka, kb in pg if has(sma, ka) == has(smb, kb)]
    g_same = g_exact = 0
    g_dmax = g_smax = 0.0
    g_bad = []
    pub = dict(a_frames=0, b_frames=0, a_rows=0, b_rows=0, both_frames=0, same_rows=0)
    for ka, kb in pg:
        A, B = ga[ka], gb[kb]
        ik = lambda v: [(x["member"], x["k"], x["alias"], x["method"]) for x in v]  # noqa: E731
        why = []
        if ik(A["insts"]) != ik(B["insts"]):
            why.append("instances %s vs %s" % (ik(A["insts"]), ik(B["insts"])))
        for f in ("has_main", "main_ranged", "main_freed"):
            if A[f] != B[f]:
                why.append("%s %s vs %s" % (f, A[f], B[f]))
        if ik(A["kept"]) != ik(B["kept"]):
            why.append("kept %s vs %s" % (ik(A["kept"]), ik(B["kept"])))
        if A["fresh"] != B["fresh"]:
            why.append("fresh %s vs %s" % (A["fresh"], B["fresh"]))
        if not why:
            d = max([dpos(x["pos"], y["pos"]) for x, y in zip(A["insts"], B["insts"])] + [0.0])
            ds = max([abs(x["rsa"][1] - y["rsa"][1]) for x, y in zip(A["insts"], B["insts"]) if x["rsa"][1] is not None and y["rsa"][1] is not None] + [0.0])
            g_dmax, g_smax = max(g_dmax, d), max(g_smax, ds)
            g_exact += d == 0.0 and ds == 0.0
            if d > o.tol_m:
                why.append("pos %.4f m" % d)
        if why:
            g_bad.append((ka, "; ".join(why)))
        else:
            g_same += 1
        pa = A["fresh"] and len(A["kept"]) > 0
        pb = B["fresh"] and len(B["kept"]) > 0
        pub["a_frames"] += pa
        pub["b_frames"] += pb
        pub["a_rows"] += len(A["kept"]) if pa else 0
        pub["b_rows"] += len(B["kept"]) if pb else 0
        if pa and pb:
            pub["both_frames"] += 1
            if ik(A["kept"]) == ik(B["kept"]) and max([dpos(x["pos"], y["pos"]) for x, y in zip(A["kept"], B["kept"])] + [0.0]) <= o.tol_m:
                pub["same_rows"] += len(A["kept"])
    rep["gsc"] = dict(frames_a=len(ga), frames_b=len(gb), common=len(pg), main_skipped_in_one=len(skipped), same=g_same, bit_identical=g_exact, max_pos_diff_m=g_dmax, max_range_sigma_diff_m=g_smax,
                      insts_a=sum(len(ga[k]["insts"]) for k, _ in pg), insts_b=sum(len(gb[k]["insts"]) for _, k in pg))
    rep["published"] = pub
    ok &= g_same == len(pg)
    rep["equal"] = bool(ok)

    m, g = rep["main"], rep["gsc"]
    print(f"main net: {m['frames_a']} / {m['frames_b']} frames, {m['common']} in both: {m['same']} identical ({m['bit_identical']} bit for bit) "
          f"({m['sightings_a']} / {m['sightings_b']} sightings), largest position difference {m['max_pos_diff_m'] * 1e3:.3f} mm")
    for x in m_bad[:o.show]:
        print(f"   main differs at {x[0]}: {x[1]} {x[2] if x[2] is not None else ''} {x[3] if x[3] is not None else ''}")
    print(f"GSC: {g['frames_a']} / {g['frames_b']} solved frames, {g['common'] + g['main_skipped_in_one']} in both, "
          f"{g['main_skipped_in_one']} of them set apart (the main net took the frame in one run only), {g['common']} compared: {g['same']} identical ({g['bit_identical']} bit for bit) ({g['insts_a']} / {g['insts_b']} "
          f"instances before the rule), largest position difference {g['max_pos_diff_m'] * 1e3:.3f} mm, range sigma {g['max_range_sigma_diff_m'] * 1e3:.3f} mm")
    for x in g_bad[:o.show]:
        print(f"   gsc differs at {x[0]}: {x[1]}")
    print(f"published (kept + fresh) on the common frames: A {pub['a_frames']} frames / {pub['a_rows']} rows, B {pub['b_frames']} / {pub['b_rows']}; "
          f"{pub['both_frames']} frames in both, {pub['same_rows']} rows identical")
    print("EQUAL" if ok else "DIFFERENT")
    if o.json:
        rep["main_diffs"] = [list(map(str, x)) for x in m_bad[:200]]
        rep["gsc_diffs"] = [list(map(str, x)) for x in g_bad[:200]]
        with open(o.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
