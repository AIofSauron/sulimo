#!/usr/bin/env python3
"""Contact sheets of the camera stage's checks (docs/architecture/ros2.md "The camera stage"):
crops side by side with big labels, written as JPEG.

    python3 -s tools/ros2/camera_stage_sheets.py shutter  --check DIR --out FILE.jpg
    python3 -s tools/ros2/camera_stage_sheets.py exposure --check DIR --out FILE.jpg
    python3 -s tools/ros2/camera_stage_sheets.py real     --real RUN/camera.mkv --sim A.mkv [--sim B.mkv ...]
                                                           --names "real,..." --labels LABELS.parquet --out FILE.jpg

shutter   camera_stage_check.py shutter's directory: per frame, about the corner the global shutter
          misses most, the exact row-by-row render | the stage | the global shutter | the stage's
          and the global shutter's difference from the exact one (x4).
exposure  camera_stage_check.py exposure's directory: per frame and exposure, about the picture's
          busiest edges, the 48-render reference | the stage | their difference (x4).
real      the same camera frames of 0185 and of sim packages (sim_run.py mirror camera.mkv, decoded
          in order), about the nearest whole labelled gate (the labels at the board's estimated pose, so
          the real gate sits off centre by the estimate's error): one column a video, one row per
          --ranges target, the crop scaled to the gate.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def label(img, text, scale=1.0):
    """A dark band over the top of a crop with the text in white, big."""
    import cv2
    out = img.copy()
    h = int(34 * scale)
    out[:h] = (out[:h] * 0.25).astype(np.uint8)
    cv2.putText(out, text, (6, int(25 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def crop(img, cx, cy, w, h):
    H, W = img.shape[:2]
    x0 = int(round(min(max(cx - w / 2, 0), W - w)))
    y0 = int(round(min(max(cy - h / 2, 0), H - h)))
    return img[y0:y0 + h, x0:x0 + w]


def diff_x4(a, b):
    return np.clip(np.abs(a.astype(int) - b.astype(int)) * 4, 0, 255).astype(np.uint8)


def row_text(img, text):
    import cv2
    band = np.zeros((40, img.shape[1], 3), np.uint8)
    cv2.putText(band, text, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([band, img])


def cmd_shutter(a):
    import cv2
    res = json.load(open(os.path.join(a.check, "shutter.json"), encoding="utf-8"))
    rows = []
    for r in res:
        tag = f"t{r['t']:07.3f}"
        ref = cv2.imread(os.path.join(a.check, f"{tag}_reference.png"))
        st = cv2.imread(os.path.join(a.check, f"{tag}_stage.png"))
        gs = cv2.imread(os.path.join(a.check, f"{tag}_global_shutter.png"))
        if ref is None or st is None or gs is None or not r["corners"]:
            continue
        c = max(r["corners"], key=lambda x: x["gs_px"])
        w, h = a.crop_w, a.crop_h
        tiles = [label(crop(ref, c["u"], c["v"], w, h), "exact, row by row"),
                 label(crop(st, c["u"], c["v"], w, h), f"the stage ({c['stage_px']:.2f} px)"),
                 label(crop(gs, c["u"], c["v"], w, h), f"global shutter ({c['gs_px']:.1f} px)"),
                 label(diff_x4(crop(st, c["u"], c["v"], w, h), crop(ref, c["u"], c["v"], w, h)), "stage - exact, x4"),
                 label(diff_x4(crop(gs, c["u"], c["v"], w, h), crop(ref, c["u"], c["v"], w, h)), "global - exact, x4")]
        rows.append(row_text(np.hstack(tiles), f"t {r['t']:.2f} s: {r['speed']:.1f} m/s, {r['rate_dps']:.0f} deg/s, gate {r['gate']} at "
                                                f"{r['range_m']:.1f} m, readout {r['readout_ms']:g} ms; corner {c['corner']} at "
                                                f"{c['range_m']:.1f} m"))
    sheet = np.vstack(rows)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"camera_stage_sheets: {len(rows)} frames -> {a.out} ({sheet.shape[1]} x {sheet.shape[0]})")


def busiest(img, w, h):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    e = cv2.boxFilter(e, -1, (w, h))
    H, W = e.shape
    e[:h // 2], e[H - h // 2:], e[:, :w // 2], e[:, W - w // 2:] = 0, 0, 0, 0
    y, x = np.unravel_index(int(np.argmax(e)), e.shape)
    return x, y


def cmd_exposure(a):
    import cv2
    res = json.load(open(os.path.join(a.check, "exposure.json"), encoding="utf-8"))
    rows = []
    for r in res:
        T = r["exposure_ms"]
        tag = f"t{r['t']:07.3f}_exp{T:g}ms"
        ref = cv2.imread(os.path.join(a.check, f"{tag}_reference.png"))
        st = cv2.imread(os.path.join(a.check, f"{tag}_stage.png"))
        if ref is None or st is None:
            continue
        x, y = busiest(ref, a.crop_w, a.crop_h)
        w, h = a.crop_w, a.crop_h
        tiles = [label(crop(ref, x, y, w, h), "48 renders over the exposure"),
                 label(crop(st, x, y, w, h), f"the stage ({r['n_sub']} instants)"),
                 label(diff_x4(crop(st, x, y, w, h), crop(ref, x, y, w, h)), "stage - reference, x4")]
        rows.append(row_text(np.hstack(tiles), f"t {r['t']:.2f} s, exposure {T:g} ms: {r['travel_px']:.1f} px of travel; "
                                                f"mean |diff| at the edges {r['stage_mad_edges']:.2f} (sharp {r['sharp_mad_edges']:.2f})"))
    sheet = np.vstack(rows)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"camera_stage_sheets: {len(rows)} rows -> {a.out} ({sheet.shape[1]} x {sheet.shape[0]})")


def label_gates(lab):
    """{file frame: [(range_outer, outer (4,2), all four outer corners seen)]} from a labels parquet
    (one row per corner: frame_id, gate_id, kpt_idx 4-7 the outer square, x, y, v, range_m_outer)."""
    out = {}
    lab = lab[lab.kpt_idx >= 4].sort_values(["frame_id", "gate_id", "kpt_idx"])
    for (f, _g), d in lab.groupby(["frame_id", "gate_id"], sort=False):
        xy = d[["x", "y"]].to_numpy(float)
        out.setdefault(int(f), []).append((float(d.range_m_outer.iloc[0]), xy, bool(np.all(d.v.to_numpy() > 0))))
    return out


def cmd_real(a):
    import cv2
    import pandas as pd
    import venue_measure as vm
    gates = label_gates(pd.read_parquet(a.labels))
    names = a.names.split(",")
    vids = [a.real] + a.sim
    if len(names) != len(vids):
        raise SystemExit("camera_stage_sheets: --names needs one name per video (the real first)")
    # per target range, the in-flight frame whose nearest whole gate is closest to it
    picks = []
    for want in (float(x) for x in a.ranges.split(",")):
        best = None
        for k, gs in gates.items():
            if k + a.first_frame < a.min_frame:
                continue
            whole = [g for g in gs if g[2] and np.all(np.isfinite(g[1]))]
            if not whole:
                continue
            g = min(whole, key=lambda x: x[0])
            if best is None or abs(g[0] - want) < abs(best[1][0] - want):
                best = (k, g)
        if best:
            picks.append(best)
    want_k = {k for k, _g in picks}
    pics = [dict(vm.video_frames(v, want_k)) for v in vids]
    rows = []
    for k, (rng, outer, _w) in sorted(picks, key=lambda x: x[1][0]):
        if any(k not in p for p in pics):
            print(f"camera_stage_sheets: file frame {k} missing from a video, skipped")
            continue
        cx, cy = outer.mean(0)
        size = max(np.ptp(outer[:, 0]), np.ptp(outer[:, 1]))
        w = int(min(1900, max(a.crop_w, 1.6 * size)))
        h = int(round(w * a.crop_h / a.crop_w))
        tiles = []
        for p_, n in zip(pics, names):
            c = crop(p_[k], cx, cy, w, h)
            tiles.append(label(cv2.resize(c, (a.crop_w, a.crop_h), interpolation=cv2.INTER_AREA if w > a.crop_w else cv2.INTER_NEAREST), n))
        rows.append(row_text(np.hstack(tiles), f"camera frame {k + a.first_frame}: the nearest gate at {rng:.1f} m "
                                                f"({w} x {h} px of the 1920 picture)"))
    sheet = np.vstack(rows)
    cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"camera_stage_sheets: {len(rows)} frames -> {a.out} ({sheet.shape[1]} x {sheet.shape[0]})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("shutter", "exposure"):
        s = sub.add_parser(name)
        s.add_argument("--check", required=True)
        s.add_argument("--out", required=True)
        s.add_argument("--crop-w", type=int, default=360)
        s.add_argument("--crop-h", type=int, default=240)
    r = sub.add_parser("real")
    r.add_argument("--real", required=True)
    r.add_argument("--sim", action="append", required=True)
    r.add_argument("--names", required=True)
    r.add_argument("--labels", required=True)
    r.add_argument("--ranges", default="4,7,11,16,24", help="the nearest gate's range (m) to pick a frame for, one row each")
    r.add_argument("--min-frame", type=int, default=900, help="the first camera frame considered (0185: the pad before ~870)")
    r.add_argument("--first-frame", type=int, default=30)
    r.add_argument("--out", required=True)
    r.add_argument("--crop-w", type=int, default=480)
    r.add_argument("--crop-h", type=int, default=320)
    a = ap.parse_args(argv)
    {"shutter": cmd_shutter, "exposure": cmd_exposure, "real": cmd_real}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
