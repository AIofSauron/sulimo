#!/usr/bin/env python3
"""What the learned detector did on a run: its `netdet` topic (one record per frame) summarised.

    python3 onboard/netdet_report.py RUN_DIR [RUN_DIR ...] [--json OUT]
        RUN_DIR: a board run (flight.aigplog, or its csv/netdet.csv from export_aigplog.py), or a
        replay's output directory (tools/replay/run.py one ... --out DIR: DIR/netdet.csv.gz)

THE NUMBERS
  frames            netdet records          net / fallback   frames whose sightings were the net's /
                                                             the classical V1pV2's (DET_NET_FALLBACK)
  inst              frames with >= 1 instance after decode, and the mean instances a frame
  net_pub           frames where the net had >= 1 sighting past the publish gate
  net_ms            tap -> instances (letterbox, inference, decode): p50 / p90 / p99 / max
                    -- THE number DET_NET_LAT_P99_MS bars (10 ms on the Orin)
  pose_ms           instances -> the net's published sightings (v2's pose, verdict, filter, cap)
  fallback_ms       the classical V1pV2 on the fallback frames only
  frame_ms          net + pose + fallback: the worker's whole frame in learned mode
On a REPLAY the times are this machine's, not the Orin's, and the replay's scoreboard does not
depend on them (the detector's latency is applied on the virtual clock); on the BOARD they are the
latency bench under the full stack (docs/learned/RUNTIME.md section 6).
"""
import argparse
import csv
import gzip
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _rows(run):
    for p in (os.path.join(run, "netdet.csv.gz"), os.path.join(run, "csv", "netdet.csv"),
              os.path.join(run, "netdet.csv")):
        if os.path.exists(p):
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rt", encoding="utf-8") as fh:
                return list(csv.DictReader(fh)), p
    log = os.path.join(run, "flight.aigplog")
    if os.path.exists(log):
        subprocess.run([sys.executable, os.path.join(HERE, "export_aigplog.py"), log], check=False,
                       stdout=subprocess.DEVNULL)
        p = os.path.join(run, "csv", "netdet.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                return list(csv.DictReader(fh)), p
    raise SystemExit("%s: no netdet topic (not a --gate-detector learned run?)" % run)


def _pct(v, q):
    if not v:
        return float("nan")
    v = sorted(v)
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarise(rows):
    f = lambda r, k: float(r[k])                                    # noqa: E731
    n = len(rows)
    fb = [r for r in rows if r["used"] == "fallback"]
    out = dict(frames=n, net=n - len(fb), fallback=len(fb), fallback_frac=len(fb) / n if n else float("nan"),
               inst_frames=sum(1 for r in rows if int(r["n_inst"]) > 0),
               inst_mean=sum(int(r["n_inst"]) for r in rows) / n if n else float("nan"),
               net_pub_frames=sum(1 for r in rows if int(r["n_net_pub"]) > 0),
               engine=sorted({r["engine"] for r in rows}))
    for k, sel in (("net_ms", rows), ("pose_ms", rows), ("fallback_ms", fb)):
        v = [f(r, k) for r in sel]
        out[k] = dict(p50=_pct(v, 50), p90=_pct(v, 90), p99=_pct(v, 99), max=max(v) if v else float("nan"))
    v = [f(r, "net_ms") + f(r, "pose_ms") + f(r, "fallback_ms") for r in rows]
    out["frame_ms"] = dict(p50=_pct(v, 50), p90=_pct(v, 90), p99=_pct(v, 99), max=max(v) if v else float("nan"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    res = {}
    for run in a.runs:
        rows, path = _rows(run)
        s = summarise(rows)
        res[run] = s
        print("%s (%s)" % (run, path))
        print("  frames %d: net %d, fallback %d (%.1f %%); an instance on %d, the net published on %d; "
              "%.2f instances a frame; engine %s"
              % (s["frames"], s["net"], s["fallback"], 100 * s["fallback_frac"], s["inst_frames"],
                 s["net_pub_frames"], s["inst_mean"], ",".join(s["engine"])))
        for k in ("net_ms", "pose_ms", "fallback_ms", "frame_ms"):
            d = s[k]
            print("  %-12s p50 %6.2f  p90 %6.2f  p99 %6.2f  max %6.2f" % (k, d["p50"], d["p90"], d["p99"], d["max"]))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
