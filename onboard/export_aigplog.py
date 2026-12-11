#!/usr/bin/env python3
"""Export an AIGP asynchronous topic log to one CSV per topic after a flight.

CSV is intentionally an offline compatibility export, never part of the flight-time
write path.  Example:

    ./export_aigplog.py ~/flightlogs/20260915_120000/flight.aigplog
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys

from topic_log import iter_records


def safe_name(topic: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", topic).strip("._") or "topic"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="flight.aigplog to export")
    ap.add_argument("--out", help="output directory (default: <log>/csv)")
    args = ap.parse_args(argv)
    outdir = args.out or os.path.join(os.path.dirname(os.path.abspath(args.log)), "csv")
    os.makedirs(outdir, exist_ok=True)
    writers: dict[str, tuple[object, csv.writer]] = {}
    counts: dict[str, int] = {}
    saw_trailer = False
    truncated = None
    try:
        for record in iter_records(args.log, on_truncated="stop"):
            if record["type"] == "stats":
                saw_trailer = True
            elif record["type"] == "truncated":
                truncated = record
            if record["type"] != "data":
                continue
            topic = record["topic"]
            if topic not in writers:
                path = os.path.join(outdir, safe_name(topic) + ".csv")
                fh = open(path, "w", newline="", encoding="utf-8")
                writer = csv.writer(fh)
                writer.writerow(["timestamp_ns", "t_mono_s", "sequence"] + record["fields"])
                writers[topic] = (fh, writer)
                counts[topic] = 0
            _, writer = writers[topic]
            writer.writerow([record["timestamp_ns"], f"{record['timestamp_ns'] / 1e9:.9f}",
                             record["sequence"]] + record["values"])
            counts[topic] += 1
    finally:
        for fh, _ in writers.values():
            fh.close()
    print(f"exported {sum(counts.values())} records across {len(counts)} topic(s) to {outdir}")
    for topic in sorted(counts):
        print(f"  {topic}: {counts[topic]}")
    if truncated is not None:
        print(f"  truncated after {truncated['records']} records ({truncated['error']}): the run was cut, "
              "probably by power loss; everything before the cut is exported")
    elif not saw_trailer:
        print("  no trailer: the run was cut before the logger could finish (power loss?); "
              "everything written before the cut is exported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
