#!/usr/bin/env python3
"""The V3 x-ray arm's ceiling table: v1pv2_frames.py outputs (arm OFF / ON / ON + gates), each
joined to its own replay's mapgate, read side by side (docs/V3_XRAY.md).

    python3 tools/replay/xray_ceiling.py OFF.parquet ON.parquet [GATES.parquet ...] [--names off,on,gates]

The FAR / OCCLUDED stratum, per published sighting:
  * range_m > 15 m, OR
  * any corner the refiner did not confirm (a v2 row with vis8 == 1 somewhere), OR
  * its bbox at least 50 % inside ANOTHER published sighting's opening on the same frame -- the
    opening being the v2 inner square when all four of its corners are present, a classical
    `inner` corners4, or else the outer square (v2 uv8 4..7 or a classical `outer` corners4, else
    the bbox) shrunk by concentric_k about its centre.
X-ray sightings (method v2+xray) are in the stratum by construction when their bbox sits in the
near gate's opening, and are also counted on their own.

Per configuration: frames; published per frame (all, in the stratum); frames with a stratum
sighting; v2 candidates per frame and the x-ray candidates (gc_reasons[0] == xray_bearing_only);
the verdict mix of the x-ray candidates; the map_status table of the stratum's publications and
of the x-ray publications; the FP proxy: no_match publications per frame (all and stratum).
"""
import argparse
import collections
import math
import sys

import numpy as np
import pandas as pd

K = 1.4986 / 2.69875
XR_TAG = "xray_bearing_only"
STATUSES = ("matched", "bearing", "duplicate", "ambiguous", "normal_tilted", "no_match", "stale",
            "not_fed", "not_offered", "unmatched")


def to1920(q):
    return np.asarray(q, float) * 2.0 + 0.5


def opening_box(r):
    """(x1, y1, x2, y2) at 1920 px of this sighting's opening, or None."""
    if r["src"] == "v2":
        uv = np.asarray(r["uv8"], float).reshape(8, 2) if r["uv8"] is not None else None
        if uv is not None and np.all(np.isfinite(uv[:4])):
            return uv[:4, 0].min(), uv[:4, 1].min(), uv[:4, 0].max(), uv[:4, 1].max()
        if uv is not None and np.all(np.isfinite(uv[4:])):
            q = uv[4:]
        else:
            q = None
    else:
        c4 = r["corners4"]
        q = np.asarray(c4, float).reshape(4, 2) if c4 is not None and len(c4) == 8 else None
        if q is not None and r["slot_set"] == "inner":
            return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    if q is None:
        x1, y1, x2, y2 = (to1920(r[k]) for k in ("x1", "y1", "x2", "y2"))
    else:
        x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    cx, cy, hw, hh = 0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * K * (x2 - x1), 0.5 * K * (y2 - y1)
    return cx - hw, cy - hh, cx + hw, cy + hh


def inside_frac(a, b):
    aa = (a[2] - a[0]) * (a[3] - a[1])
    if aa <= 0:
        return 0.0
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return iw * ih / aa if iw > 0 and ih > 0 else 0.0


def is_xr(r):
    g = r["gc_reasons"]
    return g is not None and len(g) > 0 and g[0] == XR_TAG


def stratum_flags(pub):
    flags = []
    for fid, grp in pub.groupby("frame_id", sort=False):
        rows = grp.to_dict("records")
        opens = [opening_box(r) for r in rows]
        for i, r in enumerate(rows):
            far = bool(r["range_m"] == r["range_m"] and r["range_m"] > 15.0)
            vis1 = r["src"] == "v2" and r["vis8"] is not None and any(int(v) == 1 for v in r["vis8"])
            box = tuple(to1920(r[k]) for k in ("x1", "y1", "x2", "y2"))
            nested = any(j != i and o is not None and inside_frac(box, o) >= 0.5 for j, o in enumerate(opens))
            flags.append((r["_idx"], far, vis1, nested))
    f = pd.DataFrame(flags, columns=["_idx", "far", "vis1", "nested"]).set_index("_idx")
    return f


def table(path):
    d = pd.read_parquet(path)
    d["_idx"] = np.arange(len(d))
    fp = path[:-len(".parquet")] + ".frames.parquet"
    import os
    n_frames = len(pd.read_parquet(fp)) if os.path.exists(fp) else d.frame_id.nunique()
    pub = d[d.published == True].copy()   # noqa: E712
    f = stratum_flags(pub)
    pub = pub.join(f, on="_idx")
    pub["stratum"] = pub.far | pub.vis1 | pub.nested
    pub["xr"] = pub.method == "v2+xray"
    v2 = d[d.src == "v2"]
    xr_c = v2[v2.apply(is_xr, axis=1)]
    s = pub[pub.stratum]
    out = collections.OrderedDict()
    out["frames"] = n_frames
    out["published / frame"] = len(pub) / n_frames
    out["stratum published / frame"] = len(s) / n_frames
    out["  by range > 15 m"] = int(s.far.sum())
    out["  by a vis-1 corner"] = int(s.vis1.sum())
    out["  by sitting in an opening"] = int(s.nested.sum())
    out["frames with a stratum sighting"] = int(s.frame_id.nunique())
    out["v2 candidates / frame"] = len(v2) / n_frames
    out["x-ray candidates"] = len(xr_c)
    out["x-ray candidates on frames"] = int(xr_c.frame_id.nunique())
    vm = xr_c.verdict.value_counts()
    out["x-ray verdict gate / uncertain / reject"] = "%d / %d / %d" % (vm.get("gate", 0), vm.get("uncertain", 0),
                                                                        vm.get("reject", 0))
    out["x-ray published"] = int(pub.xr.sum())
    out["x-ray published, frames"] = int(pub[pub.xr].frame_id.nunique())
    for st in STATUSES:
        n = int((s.map_status == st).sum())
        nx = int((pub[pub.xr].map_status == st).sum())
        if n or nx:
            out[f"stratum map_status {st} (x-ray of it)"] = f"{n} ({nx})"
    out["accepted in stratum (matched + bearing)"] = int(s.map_status.isin(["matched", "bearing"]).sum())
    out["FP proxy: no_match / frame, all"] = (pub.map_status == "no_match").sum() / n_frames
    out["FP proxy: no_match / frame, stratum"] = (s.map_status == "no_match").sum() / n_frames
    # where the x-ray publications matched: which gates
    g = pub[pub.xr & pub.map_status.isin(["matched", "bearing"])].map_gate.value_counts()
    out["x-ray accepted, by gate"] = ", ".join(f"{k}:{v}" for k, v in g.items()) or "-"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parquets", nargs="+")
    ap.add_argument("--names")
    a = ap.parse_args()
    names = a.names.split(",") if a.names else [f"#{i}" for i in range(len(a.parquets))]
    tabs = [table(p) for p in a.parquets]
    keys = list(tabs[0].keys())
    for t in tabs[1:]:
        for k in t:
            if k not in keys:
                keys.append(k)
    print("| quantity | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for k in keys:
        cells = []
        for t in tabs:
            v = t.get(k, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        print(f"| {k} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
