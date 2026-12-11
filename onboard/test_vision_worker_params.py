#!/usr/bin/env python3
"""The spawned vision worker gets its parameters from the parent, not from a shell.

    python onboard/test_vision_worker_params.py

Until 2026-09-21 the worker inherited every tunable through os.environ; since the params move
the parent ships params.export() in the spawn config and the worker's first act is
params.apply_export. Nothing on a laptop exercises that path (a fake flight never spawns the
worker), so this does, with no camera: the worker is started the way seqlib.sources.CameraGateSource
starts it, sent one black frame (the banner it answers with is built before any detection), and
its `gate detector:` banner must show the parent's override -- LOC_MAX_RANGE_M 13 as
"range 2-13 m" -- while a second worker started without the override says "range 2-18 m",
the file's default. The parent's own parameters are checked unchanged afterwards.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)

FAILS = []


def chk(cond, what, detail=""):
    print(("PASS " if cond else "FAIL ") + what + (("  " + detail) if detail else ""))
    if not cond:
        FAILS.append(what)


def banner_from(rows, label):
    """Start a worker with these parameter rows, send one black frame, return its screens banner."""
    import numpy as np
    import vision_proc
    cfg = dict(range_m=6.0, min_area_px=3000.0, map_mode=True, range_min_m=3.6, range_max_m=9.6,
               params=rows, nice=0)
    proc, conn = vision_proc.start(cfg)
    events, banner, deadline = [], None, time.monotonic() + 120.0
    try:
        msg = conn.recv()
        while msg[0] == "event":                  # a warn may precede ready (no C++ on a laptop)
            events.append(msg[2])
            msg = conn.recv()
        chk(msg[0] == "ready", "%s: the worker reports ready" % label, repr(msg)[:80])
        img = np.zeros((540, 960, 3), np.uint8)
        conn.send(("frame", 1.0, 0.0, 0.0, img.shape))
        conn.send_bytes(img.reshape(-1))
        while time.monotonic() < deadline:
            if not conn.poll(1.0):
                continue
            msg = conn.recv()
            if msg[0] == "event":
                events.append(msg[2])
                if msg[2].startswith("gate detector: mode"):
                    banner = msg[2]
            elif msg[0] == "result":
                break
            elif msg[0] == "error":
                events.append("ERROR " + msg[1])
                break
        conn.send(("stop",))
    finally:
        proc.join(10.0)
        if proc.is_alive():
            proc.terminate()
    chk(banner is not None, "%s: the worker sent its `gate detector:` banner" % label, " | ".join(events)[:300])
    return banner or ""


def main():
    import params
    # what start_sequence's parse_args derives for a laptop run without the C++, plus the override
    params.override({"AIGP_DRONE": "gollum", "ESKF15_NATIVE": False, "DET_NATIVE": False,
                     "DET_CORNERS_V2": True, "DET_V2_NATIVE": False, "GATE_DETECTOR_MODE": "V1pV2",
                     "DET_VERIFIED_ONLY": True, "DET_V2_FAR_BEARING": False}, "test: derived")
    base = list(params.export())
    chk(params.get("LOC_MAX_RANGE_M", live=True) == 18.0, "the file's LOC_MAX_RANGE_M is 18 m (the parent's)",
        str(params.get("LOC_MAX_RANGE_M", live=True)))

    b_default = banner_from(base, "default rows")
    chk("range 2-18 m" in b_default, "without an override the worker's filter window is the file's, 2-18 m", b_default[:160])

    rows = base + [["LOC_MAX_RANGE_M", 13.0, "test: override"]]
    b_over = banner_from(rows, "override rows")
    chk("range 2-13 m" in b_over, "with LOC_MAX_RANGE_M 13 in the rows the worker's window is 2-13 m", b_over[:160])
    chk("mode V1pV2" in b_over and "DET_VERIFIED_ONLY ON" in b_over,
        "the derived switches reached the worker (mode V1pV2, the publish gate on)", b_over[:160])

    chk(params.get("LOC_MAX_RANGE_M", live=True) == 18.0, "the parent's LOC_MAX_RANGE_M is still 18 m (the child's layer stayed in the child)")
    snap = params.snapshot()
    chk(snap["LOC_MAX_RANGE_M"]["source"] == params.FILE_SOURCE, "the parent's snapshot still credits the file for it",
        snap["LOC_MAX_RANGE_M"]["source"])

    print("\n" + ("ALL PASS" if not FAILS else "FAILED: " + ", ".join(FAILS)))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
