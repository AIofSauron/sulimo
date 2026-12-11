#!/usr/bin/env python3
"""Pair a Betaflight Blackbox log with a Jetson ``flight.aigplog`` run.

Blackbox is the authoritative high-rate FC record; the companion log is the
authoritative camera/vision/estimator record.  Find the Blackbox arm and disarm times
in Blackbox Explorer, then provide them here.  The tool fits the two-anchor affine clock
mapping and copies the immutable ``.bbl`` into the run directory when requested.

    python3 onboard/pair_blackbox.py RUN --blackbox-arm-us A --blackbox-disarm-us D [--bbl FLIGHT.bbl]

RUN's blackbox_pairing.md (written by sysid_logger.py) gives the Jetson's arm and disarm anchors; A and D are the same two
moments read in Blackbox Explorer. Writes RUN/blackbox_alignment.json (and RUN/blackbox.bbl with --bbl); refuses to overwrite.
Brought over unchanged from the PQ1 repo's jetson-mirror/target/gollum/pair_blackbox.py (2026-11-25), which sysid_logger's pairing
note names. It aligns the clocks only: no tool in this repository reads a Blackbox log (docs/runbooks/piloted-plant-flight.md).
No environment variable is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from topic_log import iter_records  # noqa: E402


def jetson_arm_anchors(log_path: str) -> tuple[float, float]:
    armed = disarmed = None
    for record in iter_records(log_path, on_truncated="stop"):
        if record["type"] != "data" or record["topic"] != "event":
            continue
        fields = dict(zip(record["fields"], record["values"]))
        if fields.get("event") == "armed" and armed is None:
            armed = record["timestamp_ns"] / 1e9
        elif fields.get("event") == "disarmed" and armed is not None:
            disarmed = record["timestamp_ns"] / 1e9
            break
    if armed is None or disarmed is None or disarmed <= armed:
        raise ValueError("could not find one ordered armed/disarmed pair in event topic")
    return armed, disarmed


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", help="run directory containing flight.aigplog")
    ap.add_argument("--blackbox-arm-us", required=True, type=int,
                    help="Blackbox timestamp at the first armed event, in microseconds")
    ap.add_argument("--blackbox-disarm-us", required=True, type=int,
                    help="Blackbox timestamp at the matching disarmed event, in microseconds")
    ap.add_argument("--bbl", help="optional Blackbox .bbl to copy into the run as blackbox.bbl")
    args = ap.parse_args(argv)
    run = os.path.abspath(args.run)
    topic_log = os.path.join(run, "flight.aigplog")
    if not os.path.isfile(topic_log):
        ap.error(f"{topic_log} does not exist")
    if args.blackbox_disarm_us <= args.blackbox_arm_us:
        ap.error("--blackbox-disarm-us must be later than --blackbox-arm-us")
    jetson_arm_s, jetson_disarm_s = jetson_arm_anchors(topic_log)
    blackbox_span_s = (args.blackbox_disarm_us - args.blackbox_arm_us) / 1e6
    scale = (jetson_disarm_s - jetson_arm_s) / blackbox_span_s
    offset_s = jetson_arm_s - scale * args.blackbox_arm_us / 1e6
    result = {
        "format": "aigp-blackbox-pair-v1",
        "jetson_log": os.path.basename(topic_log),
        "mapping": "jetson_t_mono_s = scale * blackbox_time_us / 1e6 + offset_s",
        "scale": scale,
        "offset_s": offset_s,
        "anchors": {
            "jetson_arm_t_mono_s": jetson_arm_s, "jetson_disarm_t_mono_s": jetson_disarm_s,
            "blackbox_arm_us": args.blackbox_arm_us, "blackbox_disarm_us": args.blackbox_disarm_us,
        },
    }
    if args.bbl:
        source = os.path.abspath(args.bbl)
        if not os.path.isfile(source):
            ap.error(f"{source} does not exist")
        target = os.path.join(run, "blackbox.bbl")
        if os.path.exists(target):
            ap.error(f"refusing to overwrite {target}")
        shutil.copy2(source, target)
        result["blackbox_file"] = os.path.basename(target)
        result["blackbox_sha256"] = sha256(target)
    target = os.path.join(run, "blackbox_alignment.json")
    if os.path.exists(target):
        ap.error(f"refusing to overwrite {target}")
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
        fh.write("\n")
    print(f"paired Blackbox to Jetson monotonic clock: scale={scale:.9f}, offset={offset_s:.6f} s")
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
