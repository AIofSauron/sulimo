#!/usr/bin/env python3
"""Sim-is-solid (iii): can a classifier tell a sim gate crop from a real one at the same range?

    python3 tools/ros2/realism_probe.py crops --sim-run gazebo/9006_... --sim-parquet SIM.parquet --out crops.npz
    python3 -s tools/ros2/realism_probe.py train --crops crops.npz --out DIR      (an env with torch + sklearn)

CROPS. 0185 and the sim re-shoot of it (render_poses.py at the board's estimated poses, then
sim_run.py mirror) through the same V1pV2 detector (v1pv2_frames.py parquets). A pair is one
gate in one frame that BOTH published as a classical outer quad (`corners4`, slot_set outer),
assigned to the same map gate (parity.assign): the same frame, the same gate, so the range
(the labels' range to the gate) is matched by construction, and the crop is where the detector
saw the gate on each side. Crop: the square about the quad's centre, 1.4x its larger extent,
resized to 64 x 64 (INTER_AREA) from the 1920 x 1080 picture. At most one pair per gate every
`--step` frames (adjacent frames are near-duplicates).

TRAIN. Two classifiers, real = 0 / sim = 1, balanced by construction (one of each per pair):
  * logistic regression on 46 simple features (per channel mean/std, HSV histograms, gradient
    energy, a high-pass noise level, red dominance statistics, edge sharpness);
  * a small CNN (3 conv blocks, 64x64 input, CPU), with flips as augmentation.
The pad (file frames before 870 on 0185: one view, the same picture in every fold) is left out.
5-fold cross-validation GROUPED by frame block (`--block` frames), so a frame's real and sim
crops and its near-duplicate neighbours are never split across train and test. Reported: AUC
per fold, mean and sd, per range bin on the held-out predictions; the bar is <= 0.80, the stretch
0.70 (0.5 = indistinguishable). Also written: the 16 most sim-looking and 16 most real-looking
crops of each class (held-out probabilities) as contact sheets.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
FLIGHTLOGS = os.path.expanduser("~/flightlogs")
CROP = 64
BINS = ((3, 6), (6, 10), (10, 15), (15, 18), (18, 30))


def crop_of(img, quad, size=CROP, grow=1.4):
    import cv2
    q = np.asarray(quad, float).reshape(4, 2)
    c = (q.min(0) + q.max(0)) / 2
    half = grow * float((q.max(0) - q.min(0)).max()) / 2
    M = np.array([[size / (2 * half), 0, size / 2 - c[0] * size / (2 * half)],
                  [0, size / (2 * half), size / 2 - c[1] * size / (2 * half)]])
    interp = cv2.INTER_AREA if 2 * half > size else cv2.INTER_LINEAR
    if interp == cv2.INTER_AREA:          # warpAffine has no area mode: resize the window instead
        x0, y0 = int(round(c[0] - half)), int(round(c[1] - half))
        n = int(round(2 * half))
        pad = cv2.copyMakeBorder(img, n, n, n, n, cv2.BORDER_REFLECT)
        win = pad[y0 + n:y0 + 2 * n, x0 + n:x0 + 2 * n]
        return cv2.resize(win, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.warpAffine(img, M, (size, size), flags=interp, borderMode=cv2.BORDER_REFLECT)


INNER_OVER_OUTER = 1.4986 / 2.69875     # the opening over the frame's outer side (the map's gate)


def ring_only(img, quad):
    """The picture with everything but the gate's ring (the outer quad minus the opening, the
    opening taken as the outer quad shrunk about its centre in the gate plane) set to mid grey."""
    import cv2
    q = np.asarray(quad, np.float32).reshape(4, 2)
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
    H = cv2.getPerspectiveTransform(sq, q)
    inner = cv2.perspectiveTransform((sq * INNER_OVER_OUTER)[None], H)[0]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1)
    cv2.fillConvexPoly(m, np.round(inner).astype(np.int32), 0)
    out = np.full_like(img, 128)
    out[m > 0] = img[m > 0]
    return out


def crops(a):
    import parity
    import venue_measure as vm
    labs = parity.labels_by_frame(parity.load(a.labels))
    cols = ["frame_id", "src", "published", "corners4", "slot_set", "uv8", "center_u", "center_v", "map_status", "range_m"]
    sides = {}
    for name, p in (("real", a.real_parquet), ("sim", a.sim_parquet)):
        d = parity.assign(parity.load(p, cols), labs)
        d = d[d.published & (d.slot_set == "outer") & (d.gate >= 0) & (d.gate_range >= 3) & (d.gate_range < 30)]
        d = d[d.corners4.apply(lambda c: bool(np.all(np.isfinite(np.asarray(c, float)))))]
        d = d.drop_duplicates(["frame_id", "gate"])
        sides[name] = {(int(r.frame_id), int(r.gate)): (np.asarray(r.corners4, float).reshape(4, 2), float(r.gate_range))
                       for r in d.itertuples()}
    keys = sorted(set(sides["real"]) & set(sides["sim"]))
    keys = [k for k in keys if k[0] % a.step == 0]
    want = {k[0] for k in keys}
    out = {"real": {}, "sim": {}}
    rings = {"real": {}, "sim": {}}
    for name, mkv in (("real", a.real_video), ("sim", a.sim_video)):
        for k, img in vm.video_frames(mkv, want):
            for kk in keys:
                if kk[0] == k:
                    out[name][kk] = crop_of(img, sides[name][kk][0])
                    rings[name][kk] = crop_of(ring_only(img, sides[name][kk][0]), sides[name][kk][0])
    keys = [k for k in keys if k in out["real"] and k in out["sim"]]
    X = np.stack([out["real"][k] for k in keys] + [out["sim"][k] for k in keys])
    y = np.array([0] * len(keys) + [1] * len(keys))
    meta = np.array([[k[0], k[1], sides["real"][k][1]] for k in keys] * 2, float)
    Xr = np.stack([rings["real"][k] for k in keys] + [rings["sim"][k] for k in keys])
    np.savez_compressed(a.out, X=X, Xring=Xr, y=y, meta=meta, sim=os.path.basename(a.sim_parquet))
    rng = meta[: len(keys), 2]
    print(f"realism_probe: {len(keys)} pairs (every {a.step}th frame), by range "
          + ", ".join(f"{lo}-{hi} m {int(((rng >= lo) & (rng < hi)).sum())}" for lo, hi in BINS) + f" -> {a.out}")


def features(X):
    """46 simple features per crop (BGR uint8, 64 x 64)."""
    import cv2
    F = []
    for im in X:
        f = []
        x = im.astype(np.float32)
        for c in range(3):
            f += [x[..., c].mean(), x[..., c].std()]
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        f += list(np.histogram(hsv[..., 0], 8, (0, 180))[0] / hsv[..., 0].size)
        f += list(np.histogram(hsv[..., 1], 8, (0, 256))[0] / hsv[..., 1].size)
        f += list(np.histogram(hsv[..., 2], 8, (0, 256))[0] / hsv[..., 2].size)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)
        f += [mag.mean(), np.percentile(mag, 90), np.percentile(mag, 99)]
        hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
        f += [hp.std(), np.median(np.abs(hp))]
        rd = x[..., 2] - np.maximum(x[..., 0], x[..., 1])
        f += [rd.mean(), rd.std(), np.percentile(rd, 90), (rd > 40).mean()]
        lap = cv2.Laplacian(g, cv2.CV_32F)
        f += [lap.var(), (mag > 0.5 * mag.max()).mean()]
        cr = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)[..., 1].astype(np.float32)
        crx = cv2.Sobel(cr, cv2.CV_32F, 1, 0)
        f += [np.abs(crx).mean() / max(np.abs(gx).mean(), 1e-3)]
        F.append(f)
    return np.array(F, np.float32)


def folds_by_block(meta, n_folds, block, seed=0):
    blocks = (meta[:, 0] // block).astype(int)
    ub = np.unique(blocks)
    rng = np.random.default_rng(seed)
    rng.shuffle(ub)
    fold_of = {b: i % n_folds for i, b in enumerate(ub)}
    return np.array([fold_of[b] for b in blocks])


def train(a):
    import torch
    import torch.nn as nn
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    torch.set_num_threads(a.threads)
    d = np.load(a.crops)
    X, y, meta = (d["Xring"] if a.ring else d["X"]), d["y"], d["meta"]
    keep = meta[:, 0] >= a.min_frame          # the pad: one view for 870 frames, the same picture in every fold
    X, y, meta = X[keep], y[keep], meta[keep]
    fold = folds_by_block(meta, 5, a.block)
    F = features(X)
    res = {"pairs": int(len(y) // 2), "sim": str(d["sim"]), "block_frames": a.block, "min_frame": a.min_frame, "ring_only": bool(a.ring)}
    p_log, p_cnn = np.zeros(len(y)), np.zeros(len(y))
    auc_log, auc_cnn = [], []
    for k in range(5):
        tr, te = fold != k, fold == k
        sc = StandardScaler().fit(F[tr])
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(F[tr]), y[tr])
        p_log[te] = lr.predict_proba(sc.transform(F[te]))[:, 1]
        auc_log.append(roc_auc_score(y[te], p_log[te]))
        torch.manual_seed(k)
        net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                            nn.Flatten(), nn.Linear(64, 1))
        Xt = torch.tensor(X[tr].transpose(0, 3, 1, 2) / 255.0, dtype=torch.float32)
        yt = torch.tensor(y[tr], dtype=torch.float32)
        opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        for ep in range(a.epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 64):
                idx = perm[i:i + 64]
                xb = Xt[idx]
                if torch.rand(1) < 0.5:
                    xb = xb.flip(3)
                loss = nn.functional.binary_cross_entropy_with_logits(net(xb).squeeze(1), yt[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            Xe = torch.tensor(X[te].transpose(0, 3, 1, 2) / 255.0, dtype=torch.float32)
            p_cnn[te] = torch.sigmoid(net(Xe).squeeze(1)).numpy()
        auc_cnn.append(roc_auc_score(y[te], p_cnn[te]))
        print(f"fold {k}: n {int(te.sum())}  AUC logistic {auc_log[-1]:.3f}  CNN {auc_cnn[-1]:.3f}", flush=True)
    rng = meta[:, 2]
    res["logistic"] = {"auc_folds": auc_log, "auc_mean": float(np.mean(auc_log)), "auc_sd": float(np.std(auc_log))}
    res["cnn"] = {"auc_folds": auc_cnn, "auc_mean": float(np.mean(auc_cnn)), "auc_sd": float(np.std(auc_cnn))}
    for name, p in (("logistic", p_log), ("cnn", p_cnn)):
        res[name]["auc_by_range"] = {}
        for lo, hi in BINS:
            m = (rng >= lo) & (rng < hi)
            if m.sum() > 20 and len(np.unique(y[m])) == 2:
                res[name]["auc_by_range"][f"{lo}-{hi}"] = [float(roc_auc_score(y[m], p[m])), int(m.sum() // 2)]
    # which features carry the logistic: refit on all, standardised coefficients
    sc = StandardScaler().fit(F)
    lr = LogisticRegression(max_iter=2000).fit(sc.transform(F), y)
    names = ([f"{c}_{s}" for c in "BGR" for s in ("mean", "std")] + [f"H{i}" for i in range(8)] + [f"S{i}" for i in range(8)]
             + [f"V{i}" for i in range(8)] + ["grad_mean", "grad_p90", "grad_p99", "hp_std", "hp_mad", "rd_mean", "rd_std",
                                               "rd_p90", "rd_gt40", "lap_var", "edge_frac", "chroma_to_luma_grad"])
    co = sorted(zip(names, lr.coef_[0]), key=lambda t: -abs(t[1]))[:10]
    res["logistic"]["top_features"] = [[n, float(c)] for n, c in co]
    os.makedirs(a.out, exist_ok=True)
    sheets(X, y, p_cnn, meta, a.out)
    with open(os.path.join(a.out, "realism_probe.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "auc_folds"})
                      for k, v in res.items()}, indent=1))


def sheets(X, y, p, meta, out):
    import cv2
    def sheet(idx, path, title):
        tiles = []
        for i in idx:
            t = cv2.resize(X[i], (128, 128), interpolation=cv2.INTER_NEAREST)
            t = cv2.copyMakeBorder(t, 0, 18, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(t, f"{'sim' if y[i] else 'real'} p{p[i]:.2f} {meta[i, 2]:.0f}m", (2, 141), 0, 0.38, (0, 255, 255), 1)
            tiles.append(t)
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        img = np.vstack([np.hstack(tiles[j:j + 8]) for j in range(0, len(tiles), 8)])
        img = cv2.copyMakeBorder(img, 22, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(img, title, (4, 16), 0, 0.5, (255, 255, 255), 1)
        cv2.imwrite(path, img)
    real, sim = np.where(y == 0)[0], np.where(y == 1)[0]
    sheet(real[np.argsort(-p[real])][:16], os.path.join(out, "real_most_sim_looking.jpg"), "REAL crops the CNN calls most sim (held out)")
    sheet(sim[np.argsort(p[sim])][:16], os.path.join(out, "sim_most_real_looking.jpg"), "SIM crops the CNN calls most real (held out)")
    sheet(sim[np.argsort(-p[sim])][:16], os.path.join(out, "sim_most_sim_looking.jpg"), "SIM crops the CNN calls most sim (held out)")
    sheet(real[np.argsort(p[real])][:16], os.path.join(out, "real_most_real_looking.jpg"), "REAL crops the CNN calls most real (held out)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("--real-parquet", default=os.path.expanduser("~/par/real_v1pv2/0185_auto.parquet"))
    c.add_argument("--sim-parquet", required=True)
    c.add_argument("--labels", default=os.path.expanduser("~/render_0185/labels_0185_venue.parquet"))
    c.add_argument("--real-video", default=os.path.join(FLIGHTLOGS, "gollum/0185_auto/camera.mkv"))
    c.add_argument("--sim-video", required=True)
    c.add_argument("--step", type=int, default=3)
    c.add_argument("--out", required=True)
    t = sub.add_parser("train")
    t.add_argument("--crops", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--block", type=int, default=150, help="frames per CV group (5 s at 30 fps)")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--threads", type=int, default=2)
    t.add_argument("--ring", action="store_true", help="the ring only (background and opening grey)")
    t.add_argument("--min-frame", type=int, default=870, help="drop file frames before this (0185: on the pad until 870)")
    a = ap.parse_args(argv)
    crops(a) if a.cmd == "crops" else train(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
