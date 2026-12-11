#!/usr/bin/env python3
"""make_excerpt.py -- a short bundled excerpt of a recorded run (flight.aigplog + camera.mkv + meta.json), for tools/preflight_day_one.py's
bench replay on the drone (a real-graph smoke test, never a flight or a score).

    python3 -s tools/replay/make_excerpt.py RUN_DIR OUT_DIR [--seconds 30]

The log is cut at a record boundary: its header, every schema, and every record up to `--seconds` after the first FC record (the replay
reads a log without its stats trailer as a truncated one, as it does the runs that never closed). The camera is the first frames of
camera.mkv, stream-copied (no re-encode, so the pictures are the run's own bytes). meta.json is the run's, untouched (video.first_frame).
Never cut from the run the detectors are tuned on (0185); the bundled one is 0200 (docs/runbooks/day-one-preflight.md).
Offline tooling (Python)."""
import argparse
import json
import os
import shutil
import struct
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "onboard"))
import topic_log as tl  # noqa: E402


def cut_log(src, dst, seconds):
    """copy `src` up to the first data record later than `seconds` after the first fc_ record; returns (records kept, t_end_s)"""
    t0 = None
    kept = 0
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(fi.read(tl.FILE_HEADER.size))
        schemas = {}
        while True:
            h = fi.read(tl.RECORD_HEADER.size)
            if len(h) != tl.RECORD_HEADER.size:
                break
            tag, size = tl.RECORD_HEADER.unpack(h)
            payload = fi.read(size)
            if len(payload) != size or tag == tl.STATS_TAG:
                break
            if tag == tl.SCHEMA_TAG:
                tid = struct.unpack_from("<H", payload, 0)[0]
                n, = struct.unpack_from("<H", payload, 2)
                schemas[tid] = payload[4:4 + n].decode("utf-8", "replace")
            elif tag == tl.DATA_TAG:
                tid = struct.unpack_from("<H", payload, 0)[0]
                ts = struct.unpack_from("<q", payload, 2)[0]
                if t0 is None and schemas.get(tid, "").startswith("fc_"):
                    t0 = ts
                if t0 is not None and ts > t0 + int(seconds * 1e9):
                    return kept, (ts - t0) * 1e-9
            fo.write(h + payload)
            kept += 1
    return kept, seconds


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=30.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dst = os.path.join(a.out, "flight.aigplog")
    kept, t_end = cut_log(os.path.join(a.run, "flight.aigplog"), dst, a.seconds)
    n = sum(1 for r in tl.iter_records(dst, on_truncated="stop") if r["type"] == "data")
    shutil.copyfile(os.path.join(a.run, "meta.json"), os.path.join(a.out, "meta.json"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(a.run, "camera.mkv"), "-t", f"{a.seconds + 1.0:g}", "-c", "copy",
                    os.path.join(a.out, "camera.mkv")], check=True)
    print(json.dumps(dict(records=kept, data_records=n, seconds=a.seconds, out=a.out,
                          bytes={f: os.path.getsize(os.path.join(a.out, f)) for f in sorted(os.listdir(a.out))})))


if __name__ == "__main__":
    main()
