#!/usr/bin/env python3
"""DET_V3_SEG_CHROMA's superset property, measured (docs/V3_XRAY.md 5f).

    python3 tools/replay/v3_mask_superset.py DIR_OF_PNGS [--param DET_V3_SEG_CHROMA_R_MIN=...] ...

For every frame (PNG at 1920 or the 960 tap; resized to the tap like the adapter), the segmenter's
grown mask (NativeV2.segment_masks) with the arm off and on: the flown mask's pixels missing from the
arm's mask (bar 0 on every frame), and the pixels the arm adds, per Mpx.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "flight_client"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir")
    ap.add_argument("--param", action="append", default=[], help="NAME=VALUE for the ARM's run (chroma knobs)")
    a = ap.parse_args()
    import cv2
    import numpy as np
    import params
    import v1pv2_frames as V
    params.override({"DET_V2_NATIVE": True}, "v3_mask_superset")
    import gate_v2_native as n
    K = np.eye(3)

    def core(on):
        over = {"DET_V3_SEG_CHROMA": on}
        for kv in a.param if on else []:
            k, v = kv.split("=", 1)
            over[k] = float(v)
        for k in ("DET_V3_SEG_CHROMA_R_MIN", "DET_V3_SEG_CHROMA_HUE_DEG", "DET_V3_SEG_CHROMA_NOISE_K"):
            over.setdefault(k, None)
        params.override(over, "v3_mask_superset")
        return n._native_module().NativeV2(n.config(K, None, V.TAP_W, V.TAP_H))

    off, on = core(False), core(True)
    names = sorted(x for x in os.listdir(a.frames_dir) if x.endswith(".png"))
    lost_frames = lost = added = px = 0
    for nm in names:
        img = cv2.imread(os.path.join(a.frames_dir, nm))
        if img.shape[1] != V.TAP_W:
            img = cv2.resize(img, (V.TAP_W, V.TAP_H), interpolation=cv2.INTER_LINEAR)
        img = np.ascontiguousarray(img)
        _s0, m0 = off.segment_masks(img)
        _s1, m1 = on.segment_masks(img)
        miss = int(((m0 > 0) & (m1 == 0)).sum())
        lost += miss
        lost_frames += miss > 0
        added += int(((m1 > 0) & (m0 == 0)).sum())
        px += m0.size
    print(f"{len(names)} frames: flown-mask pixels missing from the arm's mask {lost} on {lost_frames} frames "
          f"(bar 0); added {1e6 * added / max(1, px):.0f} px per Mpx")
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main())
