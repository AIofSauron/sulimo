#!/usr/bin/env python3
"""C-A3-pre: is the corner refiner's half-contrast crossing biased under motion blur? (analysis only)

    python3 tools/replay/refiner_blur_bias.py gollum/0185_auto --frames ADAPTER.parquet --out DIR
        [--exposure-ms 2] [--max-frames N]

The refiner (native/detector_v2/corners_refine.cpp edge_crossings) samples profiles of the red
dominance R - max(G, B) across an edge, half-width clamp(0.02 x arm, 8, 24) px, plateaus the
medians of the outer quarter on each side, and takes the half-contrast crossing (contrast >= 25).
The hypothesis (docs/V3_XRAY.md "C-A3-pre"): blur happens in LINEAR light, the ISP's gamma is
applied after, so the blurred ramp is asymmetric in the 8-bit image and its half-contrast
crossing moves ~0.28 L toward the darker side for a blur of L px.

Two readouts, both on map-confirmed gates of a recorded run (the adapter's rows whose map_status
is `matched`: the fusion associated the sighting to a course gate and accepted it):

 1. GAMMA vs LINEAR, per edge. For every side of every matched square (v2: the inner and the outer
    square from uv8; classical: corners4, inner or outer by slot_set), profiles are sampled the
    refiner's way across the middle 60 % of the side, and the crossing is found twice on the SAME
    pixels: on R - max(G, B) of the 8-bit image (what the refiner does) and on R - max(G, B) after
    the sRGB EOTF per channel (the gamma-linearised re-fit). For a box blur in linear light the
    linear ramp is symmetric about the true edge, so delta = gamma crossing - linear crossing is
    the bias. It is reported TOWARD THE DARKER SIDE in luminance (Rec.601 Y of the two plateaus
    in the 8-bit image): positive = the edge seen displaced into the darker region.
 2. PnP RESIDUALS, per v2 candidate with >= 6 measured corners: cv2.solvePnP (SQPNP then
    ITERATIVE) of the concentric model (1.4986 / 2.69875 m) on those corners, at the 960 tap
    calibration; each corner's residual projected on the outward direction from the gate centre;
    `thin` = mean outward residual of the inner corners - that of the outer ones (px). A ring the
    refiner sees thinner than it is reads positive. A pose cannot absorb that pattern (it changes
    the inner/outer ratio), so it survives the fit.

Image motion: the gyro (csv/fc_imu.csv, 16.4 counts per deg/s, FC frame x fwd y left z up ->
camera x right y down z fwd) interpolated at the frame's t_cap; the rotational image flow at the
edge's midpoint (normalised coordinates), times fx at the tap; v_perp = |flow . edge normal|;
L_perp = v_perp x exposure. The exposure is NOT in 0185's meta.json; onboard/sysid_logger.yaml's
flight profile pins exposuretimerange 2 ms, which is the default here (--exposure-ms).

Bins by |omega| (the gyro vector's norm): 0-50, 50-150, 150-300, > 300 deg/s.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import v1pv2_frames as V  # noqa: E402

BINS = ((0, 50), (50, 150), (150, 300), (300, math.inf))
GYRO_LSB_DPS = 16.4
STEP = 0.5
MIN_CONTRAST = 25.0
K_RATIO = 1.4986 / 2.69875


def srgb_to_linear(img_u8):
    c = img_u8.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin * 255.0


# The fitted tone curve (DET_V3_REFINE_LINEAR's; corners_refine.cpp kTONE_GAMMA / kTONE_BETA, copied
# from tools/learned/augment/sensor.py on learned-detector-blur @31428d0): lin = beta + (1 - beta) y^gamma.
TONE_GAMMA, TONE_BETA = 1.241, 0.0153


def fitted_to_linear(img_u8):
    c = img_u8.astype(np.float32) / 255.0
    return 255.0 * (TONE_BETA + (1.0 - TONE_BETA) * c ** TONE_GAMMA)


def dom_of(img):
    b, g, r = img[..., 0].astype(np.float32), img[..., 1].astype(np.float32), img[..., 2].astype(np.float32)
    return r - np.maximum(g, b)


def luma(img):
    return 0.114 * img[..., 0].astype(np.float32) + 0.587 * img[..., 1] + 0.299 * img[..., 2]


def sample(arr, xs, ys):
    return cv2.remap(arr, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def crossing(prof, offs, n_in):
    """The refiner's crossing on one profile (red side first): (offset, contrast) or (nan, c)."""
    red = np.median(prof[:n_in])
    other = np.median(prof[-n_in:])
    c = red - other
    sp = prof - 0.5 * (red + other)
    j = np.nonzero((sp[:-1] > 0) & (sp[1:] <= 0))[0]
    if not len(j):
        return math.nan, c
    j = j[np.argmin(np.abs(offs[j]))]
    f = sp[j] / (sp[j] - sp[j + 1]) if sp[j] != sp[j + 1] else 0.0
    return offs[j] + f * (offs[j + 1] - offs[j]), c


SYN_L = (0.0, 2.0, 4.0, 6.6, 10.0)


def srgb_encode(lin255):
    c = np.clip(lin255 / 255.0, 0.0, 1.0)
    return 255.0 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def synthetic_blur(p0, p1, red_inside_pt, imgs, n_prof=8):
    """3. SYNTHETIC BLUR on the real edge: the B, G, R profiles across this (still) edge are taken
    to linear light (sRGB EOTF), box-blurred along the normal by L px, gamma-encoded again, and
    the refiner's crossing on R - max(G, B) compared with the crossing of the blurred linear
    R - max(G, B). Returns {L: toward-darker delta, px} (median over profiles), or None."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    arm = float(np.hypot(*d))
    if not arm > 10.0:
        return None
    d /= arm
    n = np.array([-d[1], d[0]])
    mid = 0.5 * (p0 + p1)
    if np.dot(np.asarray(red_inside_pt) - mid, n) > 0:
        n = -n
    half_w = min(24.0, max(8.0, 0.02 * arm))
    step = STEP                                # fine sampling so the box can be any length
    pad = max(SYN_L) + 1.0
    offs_w = np.arange(-half_w - pad, half_w + pad + 1e-6, step)
    core = np.abs(offs_w) <= half_w + 1e-9
    offs = offs_w[core]
    n_in = max(2, int(round(0.5 * half_w / step)))
    ts = np.linspace(0.2 * arm, 0.8 * arm, n_prof)
    base = p0[None, :] + ts[:, None] * d[None, :]
    xs = base[:, 0:1] + offs_w[None, :] * n[0]
    ys = base[:, 1:2] + offs_w[None, :] * n[1]
    ch = [sample(imgs["bgr"][..., c], xs, ys) for c in range(3)]
    yy = sample(imgs["luma"], xs, ys)
    lin = [srgb_to_linear(np.clip(c, 0, 255).astype(np.uint8)).astype(np.float64) for c in ch]
    res = {L: [] for L in SYN_L}
    for k in range(len(ts)):
        y_red, y_oth = np.median(yy[k][core][:n_in]), np.median(yy[k][core][-n_in:])
        sgn = 1.0 if y_oth < y_red else -1.0
        for L in SYN_L:
            m = int(round(L / step))
            ker = np.ones(m + 1) / (m + 1) if m > 0 else np.ones(1)
            bl = [np.convolve(c[k], ker, mode="same") for c in lin]
            dl = (bl[2] - np.maximum(bl[1], bl[0]))[core]
            g = [srgb_encode(c) for c in bl]
            dg = (g[2] - np.maximum(g[1], g[0]))[core]
            cg, con = crossing(dg, offs, n_in)
            cl, _ = crossing(dl, offs, n_in)
            if con >= MIN_CONTRAST and np.isfinite(cg) and np.isfinite(cl):
                res[L].append(sgn * (cg - cl))
    if any(len(v) < 3 for v in res.values()):
        return None
    return {L: float(np.median(v)) for L, v in res.items()}


def edge_profiles(p0, p1, red_inside_pt, imgs, n_prof=16):
    """Per-edge statistics: delta (gamma - linear crossing, px along the outward normal, i.e.
    away from red), the two plateaus' luminance, the linear 10-90 % width, n profiles used."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    arm = float(np.hypot(*d))
    if not arm > 10.0:
        return None
    d /= arm
    n = np.array([-d[1], d[0]])
    mid = 0.5 * (p0 + p1)
    if np.dot(np.asarray(red_inside_pt) - mid, n) > 0:      # make n point AWAY from the red ring
        n = -n
    half_w = min(24.0, max(8.0, 0.02 * arm))
    step = max(STEP, half_w / 16.0)
    offs = np.arange(-half_w, half_w + 1e-6, step)
    n_in = max(2, int(round(0.5 * half_w / step)))
    ts = np.linspace(0.2 * arm, 0.8 * arm, n_prof)
    base = p0[None, :] + ts[:, None] * d[None, :]
    xs = base[:, 0:1] + offs[None, :] * n[0]
    ys = base[:, 1:2] + offs[None, :] * n[1]
    dg = sample(imgs["dom_g"], xs, ys)
    dl = sample(imgs["dom_l"], xs, ys)
    yy = sample(imgs["luma"], xs, ys)
    out = []
    for k in range(len(ts)):
        cg, con = crossing(dg[k], offs, n_in)
        if not (con >= MIN_CONTRAST) or not np.isfinite(cg):
            continue
        cl, conl = crossing(dl[k], offs, n_in)
        if not np.isfinite(cl) or not conl > 0:
            continue
        pl = dl[k]
        lo, hi = np.median(pl[-n_in:]), np.median(pl[:n_in])
        f = (pl - lo) / (hi - lo) if hi != lo else np.zeros_like(pl)
        try:                                                 # the linear ramp's 90 % -> 10 % width
            j90 = np.nonzero(f < 0.9)[0][0]
            j10 = np.nonzero(f < 0.1)[0][0]
            w = offs[j10] - offs[j90]
        except IndexError:
            w = math.nan
        out.append((cg - cl, np.median(yy[k][:n_in]), np.median(yy[k][-n_in:]), w, cg, cl))
    if len(out) < 4:
        return None
    a = np.array(out)
    return dict(delta=float(np.median(a[:, 0])), pos_g=float(np.median(a[:, 4])), pos_l=float(np.median(a[:, 5])),
                y_red=float(np.median(a[:, 1])),
                y_other=float(np.median(a[:, 2])), width=float(np.nanmedian(a[:, 3])), n=len(out),
                mid=mid, normal=n)


def squares_of(row):
    """[(4x2 tap px TL TR BR BL, 'inner'|'outer')] of a matched row."""
    out = []
    if row["src"] == "v2":
        uv = np.asarray(row["uv8_tap"], float).reshape(8, 2)
        for lo, kind in ((0, "inner"), (4, "outer")):
            q = uv[lo:lo + 4]
            if np.all(np.isfinite(q)):
                out.append((q, kind))
    else:
        c4 = row["corners4"]
        if c4 is not None and len(c4) == 8 and row["slot_set"] in ("inner", "outer"):
            q = (np.asarray(c4, float).reshape(4, 2) - 0.5) / 2.0     # 1920 -> the tap (2u + 0.5)
            out.append((q, row["slot_set"]))
    return out


def flow_at(pt, w_cam, K):
    x = (pt[0] - K[0, 2]) / K[0, 0]
    y = (pt[1] - K[1, 2]) / K[1, 1]
    wx, wy, wz = w_cam
    xd = x * y * wx - (1 + x * x) * wy + y * wz
    yd = (1 + y * y) * wx - x * y * wy - x * wz
    return np.array([xd * K[0, 0], yd * K[1, 1]])


def load_gyro(run_dir):
    g = pd.read_csv(os.path.join(run_dir, "csv", "fc_imu.csv"))
    t = g.t_mono_s.values
    w_fc = np.radians(np.stack([g.gx.values, g.gy.values, g.gz.values], 1) / GYRO_LSB_DPS)
    w_cam = np.stack([-w_fc[:, 1], -w_fc[:, 2], w_fc[:, 0]], 1)   # x right, y down, z forward
    return t, w_cam


def pnp_thin(row, K, dist):
    uv = np.asarray(row["uv8_tap"], float).reshape(8, 2)
    src = list(row["src8"])
    keep = [s for s in range(8) if np.all(np.isfinite(uv[s])) and not str(src[s]).startswith("derived")
            and str(src[s]) != "none"]
    if len(keep) < 6:
        return None
    hi, ho = 1.4986 / 2, 2.69875 / 2
    sq = lambda h: [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)]   # noqa: E731  TL TR BR BL, y down
    model = np.array(sq(hi) + sq(ho), float)
    obj, img = model[keep], uv[keep].astype(np.float64)
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    ok, rv, tv = cv2.solvePnP(obj, img, K, dist, rv, tv, True, cv2.SOLVEPNP_ITERATIVE)
    proj, _ = cv2.projectPoints(model, rv, tv, K, dist)
    proj = proj.reshape(8, 2)
    c = proj[4:].mean(0)
    res = {}
    for s in keep:
        r = uv[s] - proj[s]
        u = proj[s] - c
        u /= np.linalg.norm(u)
        res[s] = float(np.dot(r, u))
    inn = [res[s] for s in keep if s < 4]
    out = [res[s] for s in keep if s >= 4]
    if not inn or not out:
        return None
    side = float(np.linalg.norm(proj[5] - proj[4]))
    rms = float(np.sqrt(np.mean([np.sum((uv[s] - proj[s]) ** 2) for s in keep])))
    return dict(thin=float(np.mean(inn) - np.mean(out)), side=side, rms=rms, n=len(keep))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--frames", required=True, help="the adapter's parquet, joined to a replay (map_status)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exposure-ms", type=float, default=2.0)
    ap.add_argument("--tone", choices=("srgb", "fitted"), default="srgb",
                    help="the linearisation the crossing is re-found on: the sRGB EOTF (the first table) or "
                         "the fitted curve gamma 1.241 / beta 0.0153 (DET_V3_REFINE_LINEAR's)")
    ap.add_argument("--flightlogs")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--synthetic-every", type=int, default=10,
                    help="the synthetic-blur readout on every Nth edge seen at |omega| < 50 deg/s (0: off)")
    a = ap.parse_args()
    run_dir = V.resolve_run(a.run, a.flightlogs)
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_parquet(a.frames)
    m = df[(df.published == True) & (df.map_status == "matched")].copy()   # noqa: E712
    frames = sorted(m.frame_id.unique())
    if a.max_frames:
        frames = frames[:a.max_frames]
    want = set(frames)
    tg, wg = load_gyro(run_dir)

    import params
    params.override({"DET_CALIB_FRAME_W": float(V.TAP_W)}, "refiner_blur_bias: the 960 px tap")
    num = int(os.path.basename(run_dir.rstrip("/")).split("_")[0])
    drone = os.path.basename(os.path.dirname(run_dir.rstrip("/")))
    calib = V.calibration_for(drone, num) if hasattr(V, "calibration_for") else None
    if calib:
        params.override({"DET_CALIB_JSON": calib}, "refiner_blur_bias: the run's calibration")
    params.override({"AIGP_DRONE": drone}, "refiner_blur_bias")
    import camera_model as cm
    K = np.asarray(cm.CAMERA_MATRIX, float)
    dist = np.asarray(cm.DIST_COEFFS, float).reshape(-1)

    edges, cands, synth = [], [], []
    n_still = 0
    cap = cv2.VideoCapture(os.path.join(run_dir, "camera.mkv"))
    k = -1
    last = max(want)
    while k < last:
        ok, fr = cap.read()
        if not ok:
            break
        k += 1
        if k not in want:
            continue
        img = cv2.resize(fr, (V.TAP_W, V.TAP_H), interpolation=cv2.INTER_LINEAR)
        to_lin = fitted_to_linear if a.tone == "fitted" else srgb_to_linear
        imgs = dict(dom_g=dom_of(img), dom_l=dom_of(to_lin(img)), luma=luma(img),
                    bgr=img.astype(np.float32))
        rows = m[m.frame_id == k]
        t = float(rows.t_cap_s.iloc[0])
        w = np.array([np.interp(t, tg, wg[:, i]) for i in range(3)])
        wdeg = float(np.degrees(np.linalg.norm(w)))
        for _, r in rows.iterrows():
            for q, kind in squares_of(r):
                c = q.mean(0)
                for s in range(4):
                    p0, p1 = q[s], q[(s + 1) % 4]
                    mid = 0.5 * (p0 + p1)
                    # the red ring is INSIDE an outer square's sides and OUTSIDE an inner one's
                    red_pt = c if kind == "outer" else mid + (mid - c)
                    e = edge_profiles(p0, p1, red_pt, imgs)
                    if e is None:
                        continue
                    v = flow_at(e["mid"], w, K)
                    vperp = abs(float(np.dot(v, e["normal"])))
                    darker_out = e["y_other"] < e["y_red"]
                    edges.append(dict(frame=k, t=t, src=r["src"], kind=kind, side=s, omega_dps=wdeg,
                                      v_perp=vperp, L_perp=vperp * a.exposure_ms * 1e-3,
                                      delta=e["delta"], toward_dark=e["delta"] if darker_out else -e["delta"],
                                      # crossings RELATIVE TO THE REFINER'S OWN LINE (uv8), toward darker:
                                      # where the refiner put the edge against each crossing
                                      line_vs_gamma=-(e["pos_g"] if darker_out else -e["pos_g"]),
                                      line_vs_linear=-(e["pos_l"] if darker_out else -e["pos_l"]),
                                      cand=int(r["cand_idx"]) if "cand_idx" in r else -1,
                                      y_red=e["y_red"], y_other=e["y_other"], width=e["width"], n=e["n"],
                                      gate=r["map_gate"]))
                    if a.synthetic_every and wdeg < 50.0:
                        n_still += 1
                        if n_still % a.synthetic_every == 0:
                            sb = synthetic_blur(p0, p1, red_pt, imgs)
                            if sb:
                                synth.append(dict(frame=k, kind=kind, **{f"L{L:g}": v for L, v in sb.items()}))
            if r["src"] == "v2":
                p = pnp_thin(r, K, dist)
                if p:
                    cands.append(dict(frame=k, omega_dps=wdeg, gate=r["map_gate"], **p))
    E = pd.DataFrame(edges)
    C = pd.DataFrame(cands)
    Sy = pd.DataFrame(synth)
    Sy.to_csv(os.path.join(a.out, "synthetic.csv"), index=False)
    E.to_csv(os.path.join(a.out, "edges.csv"), index=False)
    C.to_csv(os.path.join(a.out, "pnp.csv"), index=False)
    rep = report(E, C, a.exposure_ms) + synth_report(Sy)
    open(os.path.join(a.out, "report.md"), "w").write(rep)
    print(rep)


def report(E, C, exp_ms):
    L = ["| |omega| deg/s | edges | median L_perp px | toward darker, mean px | median | sd | "
         "darker side = background | linear 10-90 width px | v2 cands | PnP thin, mean px | median |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lo, hi in BINS:
        e = E[(E.omega_dps >= lo) & (E.omega_dps < hi)]
        c = C[(C.omega_dps >= lo) & (C.omega_dps < hi)] if len(C) else C
        if not len(e):
            L.append(f"| {lo}-{hi} | 0 | | | | | | | {len(c)} | | |")
            continue
        L.append("| %s | %d | %.2f | %+.3f | %+.3f | %.3f | %.0f %% | %.2f | %d | %s | %s |" % (
            f"{lo}-{hi}" if math.isfinite(hi) else f"> {lo}", len(e), e.L_perp.median(), e.toward_dark.mean(),
            e.toward_dark.median(), e.toward_dark.std(), 100.0 * (e.y_other < e.y_red).mean(), e.width.median(),
            len(c), "%+.3f" % c.thin.mean() if len(c) else "", "%+.3f" % c.thin.median() if len(c) else ""))
    out = ["# Refiner blur bias (C-A3-pre)", "", f"exposure assumed {exp_ms:g} ms; {len(E)} edges, "
           f"{len(C)} v2 candidates with >= 6 measured corners", ""] + L + [""]
    if len(E) > 10:
        x, y = E.L_perp.values, E.toward_dark.values
        A = np.vstack([x, np.ones_like(x)]).T
        (s, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        r = np.corrcoef(x, y)[0, 1]
        out.append(f"fit toward_dark = {s:.3f} x L_perp {b:+.3f} px (r = {r:.3f}); the hypothesis is slope 0.28")
        xw = E.v_perp.values * 1e-3
        ok = np.isfinite(E.width.values)
        if ok.sum() > 10:
            A = np.vstack([xw[ok], np.ones(ok.sum())]).T
            (sw, bw), *_ = np.linalg.lstsq(A, E.width.values[ok], rcond=None)
            out.append(f"linear 10-90 width = {sw:.3f} px per (px/ms of edge speed) {bw:+.3f} px: a box blur of "
                       f"t ms gives 0.8 t, so the exposure the edges imply is {sw / 0.8:.2f} ms")
        for kind in ("inner", "outer"):
            e = E[E.kind == kind]
            out.append(f"  {kind} sides: {len(e)} edges, toward darker mean {e.toward_dark.mean():+.3f} px")
    return "\n".join(out) + "\n"


def synth_report(Sy):
    if not len(Sy):
        return ""
    cols = [f"L{L:g}" for L in SYN_L]
    out = ["", "## Synthetic blur on still edges (box blur in linear light, sRGB re-encode)", "",
           f"{len(Sy)} edges at |omega| < 50 deg/s. toward-darker delta of the refiner's crossing against the blurred "
           "linear crossing, px; `added` is the delta minus the same edge's L = 0 value.", "",
           "| L px | mean | median | added mean | added median | 0.28 L |", "|---|---|---|---|---|---|"]
    base = Sy[cols[0]]
    for L, c in zip(SYN_L, cols):
        add = Sy[c] - base
        out.append(f"| {L:g} | {Sy[c].mean():+.3f} | {Sy[c].median():+.3f} | {add.mean():+.3f} | {add.median():+.3f} | {0.28 * L:.2f} |")
    x = np.concatenate([np.full(len(Sy), L) for L in SYN_L])
    y = np.concatenate([(Sy[c] - base).values for c in cols])
    s = float(np.dot(x, y) / np.dot(x, x))
    out.append("")
    out.append(f"slope of the added bias through the origin: {s:.3f} px per px of blur (the hypothesis: 0.28)")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
