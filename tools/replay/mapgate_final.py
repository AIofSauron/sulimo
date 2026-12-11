#!/usr/bin/env python3
"""mapgate_final.py -- a run's mapgate records folded to the one in effect per row (--gate-map-oosm-s, 2026-11-09).

With the out-of-sequence fusion on, a row offered again is logged again, status "redo:<status>" (map_fusion.py
FrameResult.redo; start_sequence.py and native/eskf/fusion_host.cpp log it). A row's LAST record is the one in effect: what
in-order delivery decides. A scorer that reads mapgate takes `final(df)`; a run without redo rows comes back unchanged.

    python3 tools/replay/mapgate_final.py RUN_DIR OUT_DIR     OUT_DIR/mapgate.csv.gz folded, every other file linked

A row is (t_cap, method, range_m, az_deg, el_deg): mapgate has no sighting id, and these are what the re-logged record repeats
of its sighting (the same values, as offered). The status loses its "redo:" prefix.
"""
import os
import sys

REDO = "redo:"
KEY = ("t_cap", "method", "range_m", "az_deg", "el_deg")


def final(mg):
    """mapgate (a pandas DataFrame) -> the last record of every row, in the order of the rows' first records, status without
    the redo: prefix; unchanged (a copy) when no record is a redo"""
    mg = mg.copy()
    st = mg["status"].astype(str)
    if not st.str.startswith(REDO).any():
        return mg
    mg["status"] = st.str.replace(REDO, "", regex=False)
    import pandas as pd
    k = pd.concat([mg[c].astype(float).round(9) if c != "method" else mg[c].astype(str) for c in KEY], axis=1)
    k.columns = list(KEY)
    tup = list(map(tuple, k.itertuples(index=False)))
    first = {}
    for i, t in enumerate(tup):
        first.setdefault(t, i)
    last = {t: i for i, t in enumerate(tup)}
    keep = sorted(last.values(), key=lambda i: first[tup[i]])
    return mg.iloc[keep].reset_index(drop=True)


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    import pandas as pd
    src, dst = argv[1:3]
    os.makedirs(dst, exist_ok=True)
    for f in os.listdir(src):
        out = os.path.join(dst, f)
        if f == "mapgate.csv.gz":
            mg = pd.read_csv(os.path.join(src, f))
            n = int(mg["status"].astype(str).str.startswith(REDO).sum())
            fin = final(mg)
            fin.to_csv(out, index=False, float_format="%.17g")
            print(f"mapgate: {len(mg)} records, {n} redo, {len(fin)} rows -> {out}")
        elif not os.path.exists(out):
            os.symlink(os.path.abspath(os.path.join(src, f)), out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
