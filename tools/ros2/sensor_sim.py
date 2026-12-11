#!/usr/bin/env python3
"""Gollum's sensor on a Gazebo picture: the tone curve, the optics' PSF, the Poisson-Gaussian
noise and the clipping, fitted so that a packaged sim run (camera.mkv after the board's H.264)
measures like 0185 with the blur branch's own instruments.

    python3 tools/ros2/sensor_sim.py fit --renders DIR --labels LABELS.parquet --run RUN --out DIR
    (used by render_poses.py --sensor FILE; the fitted file is tools/ros2/venue/sensor_fit.json)

THE MODEL is tools/learned/augment/sensor.py's (this tree since the learned-detector merge 071a261;
written on learned-detector-blur, commit 31428d0)
(byte-identical at 01771de), with its fitted constants VENDORED here (sensor_params.json):

  * T, linear light <-> the file's 8-bit value: lin(y) = BETA + (1 - BETA) y^GAMMA, y = value/255,
    lin in 0..255 "linear DN"; GAMMA 1.2411892385014884, BETA 0.0153126705853613 (fit_tone on
    Gollum's exposure ladders 0053/0059/0065/0072, <= 2 ms);
  * the noise of the RECORDED picture, sigma^2(I) = a I + b in linear DN; 0185's fit
    a = 0.018156283972380328, b ~ 0 (estimate_noise + fit_noise on 0185's camera.mkv);
  * each channel clipped to [0, 255] after T.

THE RENDER IS TAKEN AS THE CAMERA'S DISPLAY-REFERRED OUTPUT. The venue look's colours are 0185's
file values and its light gain makes the rendered panel read like the real one (ros2.md, "The
light"), so a sharp, noise-free render is what the file would hold with no noise and no blur:
lin = T^-1(render). Everything below happens in that linear light, and T goes back on at the end;
with sigma 0, a 0 and one sub-pose the picture comes back unchanged (to rounding).

    lin  = T^-1(render)          (per sub-pose, averaged here for motion blur: render_poses.py)
    lin  = GaussianBlur(lin, PSF sigma)          the optics + ISP sharpness
    lin += N(0, a_pre lin + b_pre)               the sensor, BEFORE the codec
    out  = clip(T(lin), 0, 255)

THE FIT (`fit`). H.264 at 8 Mb/s smooths noise and edges, and 0185's noise and its 2.94 px rest edge
width were both measured AFTER it, so both are fitted through the codec: stretches of a sharp sim
render (render_poses.py at the board's estimated poses; 14 clips of 60 consecutive frames, so the
encoder sees a run and not stills -- encoded as stills, a frame costs an I-frame's bits and the
noise is quantised away) put through the model, encoded as sim_run.py encodes camera.mkv, decoded,
and measured with sensor.py's own fitter (image_patch_stats on T^-1 of the picture, estimate_noise,
fit_noise; 4 frames of each of 10 clips = 40, `sensor.py fit-noise`'s count) and edge_width.py's
quad_edges w_grad on the outer squares of gates at rest (4 more clips; the labels' outer corners,
area >= 30000 px, all four seen). Stage 1 bisects the PSF sigma on the width with no noise, stage 2
bisects log a_pre on the measured a, stage 3 bisects the PSF again with the noise on (the noise
widens the measured edge by ~0.26 px, and 0185's width was read through its own noise). Bars: the
width within 0.05 px, a within 20 %.

THE TARGET a. sensor_params.json's 0185 a (0.01816) came from `sensor.py fit-noise`, which picks its
40 frames by seeking to linspace(0, CAP_PROP_FRAME_COUNT - 10); 0185's camera.mkv reports a garbage
frame count (-2.8e17 here), so those seeks are not the frames meant and the number does not
reproduce (0.0109 on a rerun here). On the 40 frames this fit measures, decoded in order, 0185's a
is 0.00416, and that is the default target (`--a-target` to override).

THE CLIPS UNDERSTATE A WHOLE RUN. Packaged as one stream (sim_run.py mirror), the run keeps about
twice the noise its 60-frame clips keep at the same a_pre (most likely, not checked: x264's rate control settles over
hundreds of frames, and on the sim's simple pictures it settles at a lower quantiser). So the fit
gives the PSF and a first a_pre, and `check-run` sets a_pre on the whole run (each trial the whole
run through the model, encoded once, measured on the same 40 frames). The result
(venue/sensor_fit.json, 2026-10-10, on the 2 ms sub-pose render with the signs): PSF sigma 1.816 px
(clips: rest width 2.91 px), a_pre 0.046 linear DN per linear DN (sigma 2.1 DN at a linear level of
100, before the codec); the packaged run (gazebo/9006) measures a 0.00376 (-9.6 % of 0.00416) and
a rest width of 2.82 px on the label quads (0185: 3.03 on the same quads, 2.94 on the detector's).
Whole-run trials: a_pre 0.433 -> 0.00893, 0.11 -> 0.00560, 0.046 -> 0.00376.

Not modelled: the gain-dependent darkening of an auto-exposure (0185 pinned 2 ms; its gain
ranged 1-16 and is not logged), rolling shutter, white balance, the ISP's denoiser and sharpener
as such (the PSF stands in for the net sharpness).
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

GAMMA = 1.2411892385014884
BETA = 0.0153126705853613
A_0185 = 0.006916485475560085          # recorded (after H.264), linear DN per linear DN: the blur branch's
                                       # refit decoded in order (37b1943; 0.01816 before, the seeking sampler).
                                       # The fit's target is the same-frames a (sensor_fit.json a_target), not this.
B_0185 = 0.0
REST_WIDTH_0185 = 2.94                 # edge_width.py w_grad at 0-3 deg/s, 0185 (blur branch README)
SOURCE = "tools/learned/augment/sensor.py + sensor_params.json, learned-detector-blur 31428d0"
BLUR_TREE = os.path.join(REPO, "tools", "learned")    # merged into learned-detector at 071a261 (was the blur worktree)
FIT_FILE = os.path.join(HERE, "venue", "sensor_fit.json")


def to_linear(y):
    y = np.asarray(y)
    if y.dtype == np.uint8:                       # the pictures: a table, the same numbers
        return _LUT[y]
    yy = np.clip(y.astype(np.float64) / 255.0, 0.0, 1.0)
    return 255.0 * (BETA + (1.0 - BETA) * yy ** GAMMA)


_LUT = 255.0 * (BETA + (1.0 - BETA) * (np.arange(256) / 255.0) ** GAMMA)


def to_display(lin):
    x = np.clip((np.asarray(lin, np.float64) / 255.0 - BETA) / (1.0 - BETA), 0.0, None)
    return 255.0 * x ** (1.0 / GAMMA)


def to_uint8(lin):
    return np.clip(np.rint(to_display(lin)), 0, 255).astype(np.uint8)


def chroma_blur(img_bgr, sigma):
    """The camera's chroma resolution: Cr and Cb (OpenCV YCrCb of the 8-bit picture) through a
    Gaussian of `sigma` px, luma untouched. Stands in for the ISP's chroma noise reduction and the
    4:2:0 path; fitted on the gate ring's red dominance against range (venue/sensor_fit.json)."""
    import cv2
    y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    for c in (1, 2):
        y[..., c] = cv2.GaussianBlur(y[..., c], (0, 0), sigma)
    return cv2.cvtColor(np.clip(np.rint(y), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def chroma_noise(img_bgr, cn, rng):
    """The camera's chroma noise, after the chroma blur: in OpenCV YCrCb of the 8-bit picture, Cr
    and Cb each get white Gaussian noise blurred by `sigma_px` (full resolution) and renormalised
    to unit std, times a std that depends on the luma (`levels` 8-bit luma, `cr_std` / `cb_std`
    8-bit units, linear between, flat outside); luma untouched. Fitted on 0185's flats through
    the codec (`chroma-fit`)."""
    import cv2
    y = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    sig = float(cn["sigma_px"])
    for c, key in ((1, "cr_std"), (2, "cb_std")):
        n = rng.standard_normal(y.shape[:2]).astype(np.float32)
        if sig > 0:
            n = cv2.GaussianBlur(n, (0, 0), sig)
            n /= float(np.sqrt(_unit_var(sig)))
        y[..., c] += np.interp(y[..., 0], cn["levels"], cn[key]).astype(np.float32) * n
    return cv2.cvtColor(np.clip(np.rint(y), 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def rgb_noise(img_bgr, rn, rng):
    """Per-channel sensor noise in linear light, by level: each of B, G, R gets Gaussian noise of the
    variance its own table gives at the pixel's linear level (`levels` linear DN, `var` {"B", "G", "R"}
    linear DN^2, linear between, flat outside), blurred by `sigma_px` and renormalised to unit
    variance, on T^-1 of the picture; T goes back on. Applied last (after the chroma blur), because
    its targets are 0185's per-channel flats measured on the recorded file, after the ISP. Replaces
    a_pre and chroma_noise when present (`rgb-fit` writes a_pre 0 and no chroma_noise)."""
    import cv2
    lin = to_linear(img_bgr).astype(np.float32)
    sig = float(rn.get("sigma_px", 0.0))
    for c, key in enumerate("BGR"):
        n = rng.standard_normal(lin.shape[:2]).astype(np.float32)
        if sig > 0:
            n = cv2.GaussianBlur(n, (0, 0), sig)
            n /= float(np.sqrt(_unit_var(sig)))
        sd = np.sqrt(np.maximum(np.interp(lin[..., c], rn["levels"], rn["var"][key]), 0.0)).astype(np.float32)
        lin[..., c] += sd * n
    return to_uint8(lin)


def _unit_var(sig):
    """The variance a 2-D Gaussian blur of `sig` px leaves of unit white noise: 1 / (4 pi sig^2)
    for a wide kernel, summed exactly over OpenCV's own kernel here (it truncates)."""
    import cv2
    k = cv2.getGaussianKernel(int(2 * round(4 * sig) + 1) if sig >= 0.8 else int(2 * round(3 * sig) + 1), sig).ravel()
    return float(np.sum(k ** 2) ** 2)


class Sensor:
    def __init__(self, psf_sigma=0.0, a=0.0, b=0.0, seed=0, chroma_sigma=0.0, chroma_noise=None, rgb_noise=None):
        self.psf_sigma, self.a, self.b = float(psf_sigma), float(a), float(b)
        self.chroma_sigma = float(chroma_sigma)
        self.chroma_noise = chroma_noise          # {"sigma_px", "levels", "cr_std", "cb_std"} or None
        self.rgb_noise = rgb_noise                # {"sigma_px", "levels", "var": {"B", "G", "R"}} or None
        self.rng = np.random.default_rng(seed)

    @classmethod
    def load(cls, path=FIT_FILE, seed=0):
        d = json.load(open(path, encoding="utf-8"))
        return cls(d["psf_sigma_px"], d["a_pre"], d.get("b_pre", 0.0), seed, d.get("chroma_sigma_px", 0.0),
                   d.get("chroma_noise"), d.get("rgb_noise"))

    def apply_linear(self, lin):
        """Linear (H, W, 3) float -> uint8 BGR through PSF, noise, T, clipping."""
        import cv2
        lin = np.asarray(lin, np.float32)
        if self.psf_sigma > 0:
            lin = cv2.GaussianBlur(lin, (0, 0), self.psf_sigma)
        if self.a > 0 or self.b > 0:
            var = np.clip(self.a * lin + self.b, 0.0, None)
            lin = lin + np.sqrt(var) * self.rng.standard_normal(lin.shape).astype(np.float32)
        out = to_uint8(lin)
        if self.chroma_sigma > 0:
            out = chroma_blur(out, self.chroma_sigma)
        if self.chroma_noise:
            out = chroma_noise(out, self.chroma_noise, self.rng)
        if self.rgb_noise:
            out = rgb_noise(out, self.rgb_noise, self.rng)
        return out

    def apply(self, img_bgr):
        return self.apply_linear(to_linear(img_bgr))


# ------------------------------------------------------------------------- the fit -----
def blur_modules(tree=BLUR_TREE):
    """sensor.py and edge_width.py of the blur branch, imported from its tree (copied nothing)."""
    if not os.path.isdir(os.path.join(tree, "augment")):
        sys.exit(f"sensor_sim: the fit reads the blur tree {tree}, which is at the tag archive/pq2-full-research (--blur-tree DIR)")
    if tree not in sys.path:
        sys.path.insert(0, tree)
    from augment import sensor as S
    from augment import edge_width as E
    assert abs(S.ToneCurve().gamma - 2.2) < 1e-9          # the class default; the fit is in the json
    t, n = S.load_params(session="0185_auto")
    if abs(t.gamma - GAMMA) > 1e-12 or abs(t.beta - BETA) > 1e-12 or abs(n.a - A_0185) > 1e-12:
        raise SystemExit(f"sensor_sim: the blur tree's sensor_params.json ({t.gamma}, {t.beta}, a {n.a}) is not the "
                         f"vendored one ({GAMMA}, {BETA}, a {A_0185})")
    return S, E


def encode_decode(imgs, work):
    """The pictures through sim_run.encode (the board's H.264 settings) and back."""
    import cv2
    import sim_run
    os.makedirs(work, exist_ok=True)
    frames = []
    for i, im in enumerate(imgs):
        p = os.path.join(work, f"f{i:06d}.png")
        cv2.imwrite(p, im)
        frames.append((i, None, i / 30.0, p))
    mkv = os.path.join(work, "camera.mkv")
    enc = os.path.join(work, "enc")
    sim_run.encode(frames, mkv, enc)
    cap = cv2.VideoCapture(mkv)
    out = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        out.append(im)
    if len(out) != len(imgs):
        raise SystemExit(f"sensor_sim: {len(out)} decoded of {len(imgs)}")
    return out


CLIP_HALF = 30          # a clip is 60 consecutive frames (two of the board's GOPs): the codec sees a run, not stills
NOISE_OFFSETS = (-15, -5, 5, 15)


def clip_frames(names, c):
    s = set(names)
    return [cf for cf in range(c - CLIP_HALF, c + CLIP_HALF) if cf in s]


def noise_a(frames_bgr, S):
    """sensor.py's own fitter on decoded pictures: T^-1, image_patch_stats, estimate_noise, fit_noise."""
    st = [S.image_patch_stats(to_linear(f).astype(np.float32)) for f in frames_bgr]
    m, v, c = S.estimate_noise(stats=st)
    return S.fit_noise(m, v, c)


def measure(sensor, clips, rest, S, E, work, read):
    """(a, b, median rest w_grad, n edges) of the model through the codec. clips: [(frames, measured
    frames)]; rest: {frame: [outer quads]}. Each clip is encoded on its own, as a stretch of a run."""
    meas, widths = [], []
    for j, (frames, picked) in enumerate(clips):
        cdir = os.path.join(work, f"c{j}")
        dec = encode_decode([sensor.apply(read(cf)) for cf in frames], cdir)
        shutil.rmtree(cdir, ignore_errors=True)           # 60 PNGs + the stream: GBs over a fit
        for cf, f in zip(frames, dec):
            if cf in picked:
                meas.append(f)
            for q in rest.get(cf, []):
                widths += [e["w_grad"] for e in E.quad_edges(f, q)]
    a, b = noise_a(meas, S) if meas else (math.nan, math.nan)
    return a, b, float(np.median(widths)) if widths else math.nan, len(widths)


def real_target(run, first, picked, S):
    """0185's a on exactly the frames the sim is measured on, decoded in order (venue_measure)."""
    import venue_measure
    want = {cf - first for cf in picked}
    frames = [img for _k, img in venue_measure.video_frames(os.path.join(run, "camera.mkv"), want)]
    return noise_a(frames, S), len(frames)


def fit(a):
    import cv2
    import parity
    import venue_measure
    S, E = blur_modules(a.blur_tree)
    labs = parity.labels_by_frame(parity.load(a.labels))
    poses = venue_measure.RunPoses(a.run)
    names = sorted(int(n[:6]) for n in os.listdir(a.renders) if n.endswith(".png"))
    first = poses.first
    # rest: the estimate turning under 3 deg/s and moving under 0.05 m/s, gates with all four outer
    # corners seen and area >= 30000 px (edge_width.py's own bars)
    rest = {}
    for cf in names:
        p0, p1 = poses.at(cf - 1, clamp=True), poses.at(cf + 1, clamp=True)
        if p0 is None or p1 is None:
            continue
        dt = max(p1[0] - p0[0], 1e-3)
        dR = p1[2] @ p0[2].T
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(dR) - 1) / 2)))) / dt
        if ang > 3.0 or np.linalg.norm(p1[1] - p0[1]) / dt > 0.05:
            continue
        quads = [outer for g, R, inner, outer, v in labs.get(cf - first, [])
                 if np.all(v[4:] == 2) and E.quad_area(outer) >= E.MIN_AREA_PX]
        if quads:
            rest[cf] = quads
    if not rest:
        raise SystemExit("sensor_sim: no rest frame with a big gate")
    lo_, hi_ = names[0] + CLIP_HALF, names[-1] - CLIP_HALF
    centres = [int(c) for c in np.linspace(lo_, hi_, a.clips)]
    rk = sorted(rest)
    rest_centres = [rk[int(i)] for i in np.linspace(0, len(rk) - 1, a.rest_clips)]
    clips = [(clip_frames(names, c), {c + o for o in NOISE_OFFSETS}) for c in centres]
    clips += [(clip_frames(names, c), set()) for c in rest_centres]
    picked = sorted(set().union(*[p for _f, p in clips]) & set(names))
    rest = {cf: q for cf, q in rest.items() if any(cf in f for f, _p in clips)}
    (a_real, b_real), n_real = real_target(a.run, first, picked, S)
    target = a.a_target if a.a_target else a_real
    print(f"sensor_sim: {len(clips)} clips of {2 * CLIP_HALF} frames; noise on {len(picked)} frames, 0185 there: "
          f"a {a_real:.4g} b {b_real:.3g} ({n_real} decoded); target a {target:.4g}; rest frames {len(rest)}", flush=True)
    cache = {}

    def read(cf):
        if cf not in cache:
            cache[cf] = cv2.imread(os.path.join(a.renders, f"{cf:06d}.png"))
        return cache[cf]
    work = tempfile.mkdtemp(prefix="sensor_fit_", dir=a.scratch)
    try:
        return _fit_stages(a, S, E, clips, rest, read, work, target, a_real, b_real, centres, rest_centres, picked)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _fit_stages(a, S, E, clips, rest, read, work, target, a_real, b_real, centres, rest_centres, picked):
    log = []

    def step(tag, sig, a_pre, seed=0):
        am, bm, wm, n = measure(Sensor(sig, a_pre, 0.0, seed=seed), clips, rest, S, E, os.path.join(work, tag), read)
        log.append({"stage": tag, "psf": sig, "a_pre": a_pre, "a": am, "b": bm, "w": wm, "n_edges": n})
        print(f"sensor_sim: {tag}: psf {sig:.4f} a_pre {a_pre:.4g} -> a {am:.4g} ({100 * (am / target - 1):+.1f} % of "
              f"{target:.4g}), width {wm:.3f} px (target {a.width:.2f}, {n} edges)", flush=True)
        return am, wm
    if a.psf is not None:
        # stage 1 given (--psf): stage 2 bracketed a decade either side of --a-pre, then stage 3
        sig, w_psf = a.psf, math.nan
        la = math.log10(a.a_pre)
        llo, lhi = la - 1.0, la + 1.0
        for it in range(a.iters):
            am, wn = step(f"noise{it}", sig, 10 ** la, seed=it)
            if abs(am / target - 1) <= 0.20:
                break
            llo, lhi = (llo, la) if am > target else (la, lhi)
            la = 0.5 * (llo + lhi)
    elif a.resume_from:
        # stages 1 and 2 from an earlier fit of the same frames (its log kept in front of this one's)
        prev = json.load(open(a.resume_from, encoding="utf-8"))
        log += [prev["sharp"]] + prev["iterations"]
        sig, la, w_psf = prev["psf_sigma_px"], math.log10(prev["a_pre"]), prev["width_psf_only_px"]
        am, wn = prev["measured"]["a"], prev["measured"]["w"]
    else:
        step("sharp", 0.0, 0.0)
        # 1. the PSF with no noise: bisection on the rest width
        lo, hi, sig = 0.0, 3.0, 1.0
        for it in range(a.iters):
            _am, wm = step(f"psf{it}", sig, 0.0)
            if abs(wm - a.width) <= 0.05:
                break
            lo, hi = (lo, sig) if wm > a.width else (sig, hi)
            sig = 0.5 * (lo + hi)
        w_psf = wm
        # 2. the pre-codec noise at that PSF: bisection on log10(a_pre) (the measured a rises with it)
        llo, lhi, la = -3.0, 3.0, math.log10(max(target, 1e-3))
        for it in range(a.iters):
            am, wn = step(f"noise{it}", sig, 10 ** la, seed=it)
            if abs(am / target - 1) <= 0.20:
                break
            llo, lhi = (llo, la) if am > target else (la, lhi)
            la = 0.5 * (llo + lhi)
    # 3. the noise widens the measured edge (0185's 2.94 px was read through its own noise): the PSF
    #    again, bisected with the noise on, then the noise re-checked at the new PSF
    if abs(wn - a.width) > 0.05:
        lo, hi = (0.0, sig) if wn > a.width else (sig, 3.0)
        for it in range(a.iters):
            sig = 0.5 * (lo + hi)
            am, wn = step(f"joint{it}", sig, 10 ** la, seed=100 + it)
            if abs(wn - a.width) <= 0.05:
                break
            lo, hi = (lo, sig) if wn > a.width else (sig, hi)
    ok = abs(wn - a.width) <= 0.05 and abs(am / target - 1) <= 0.20
    res = {"source": SOURCE, "gamma": GAMMA, "beta": BETA, "a_0185_sensor_params": A_0185,
           "a_0185_same_frames": a_real, "b_0185_same_frames": b_real, "a_target": target,
           "rest_width_target_px": a.width, "psf_sigma_px": sig, "a_pre": 10 ** la, "b_pre": 0.0,
           "width_psf_only_px": w_psf, "width_px": wn, "measured": log[-1], "sharp": log[0],
           "iterations": log[1:], "clip_centres": centres, "rest_clip_centres": rest_centres,
           "noise_frames": picked, "renders": os.path.abspath(a.renders), "converged": bool(ok)}
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("psf_sigma_px", "a_pre", "a_target", "measured", "converged")}, indent=1))
    return res


CHROMA_SCALES = (1, 4)                 # full resolution, and 4x down (the blotches)
CHROMA_LEVELS = (0, 24, 48, 80, 128, 200)   # 8-bit luma bins: [0, 24), [24, 48), ...


def _chroma_patch_stats(img_bgr, scale, S):
    """Per 16 x 16 patch at 1/scale resolution: (luma mean, luma texture, Cr residual var, Cb residual
    var) in 8-bit YCrCb units, with sensor.py's own patch statistics (5-point Laplacian residual,
    sigma-4 smoothed texture), so the flat patches are chosen the way the luma noise's are."""
    import cv2
    im = img_bgr if scale == 1 else cv2.resize(img_bgr, (img_bgr.shape[1] // scale, img_bgr.shape[0] // scale),
                                                interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ym, _yv, yt = S._patch_stats(ycc[..., 0])
    _m, crv, _t = S._patch_stats(ycc[..., 1])
    _m, cbv, _t = S._patch_stats(ycc[..., 2])
    return ym, yt, crv, cbv


def chroma_stats(frames_bgr, S, flat_frac=0.5, min_patches=20):
    """{scale: {level_lo: (Cr var, Cb var, n)}}: per luma bin, the flattest half of the patches (by the
    luma's texture), the median of their chroma residual variances. The chroma noise's amplitude
    and, through the two scales, its grain: white noise loses ~16x its variance on a 4x area
    downsample, a blotch with a correlation length of several px keeps most of it."""
    out = {}
    for sc in CHROMA_SCALES:
        st = [_chroma_patch_stats(f, sc, S) for f in frames_bgr]
        ym, yt, crv, cbv = (np.concatenate([x[i] for x in st]) for i in range(4))
        lev = {}
        for lo, hi in zip(CHROMA_LEVELS[:-1], CHROMA_LEVELS[1:]):
            sel = (ym >= lo) & (ym < hi)
            if sel.sum() < min_patches / flat_frac:
                continue
            s2 = sel & (yt <= np.quantile(yt[sel], flat_frac))
            lev[lo] = (float(np.median(crv[s2])), float(np.median(cbv[s2])), int(s2.sum()))
        out[sc] = lev
    return out


def chroma_table(st):
    return " | ".join(f"x{sc}: " + ", ".join(f"Y{lo}+ {v[0]:.2f}/{v[1]:.2f}" for lo, v in lev.items())
                      for sc, lev in st.items())


CN_LEVELS = (12.0, 36.0, 64.0, 104.0, 164.0)     # the centres of CHROMA_LEVELS' bins


def _clips_of(noise_frames, names):
    """The fit's clips again: its noise frames come four to a clip (NOISE_OFFSETS about the centre)."""
    nf = sorted(int(x) for x in noise_frames)
    out = []
    for i in range(0, len(nf), len(NOISE_OFFSETS)):
        grp = nf[i:i + len(NOISE_OFFSETS)]
        c = int(round(np.mean(grp)))
        out.append((clip_frames(names, c), set(grp)))
    return out


def chroma_fit(a):
    """The chroma noise's grain and amplitude, through the codec, against 0185 on the same 40 frames.
    For each grain `sigma_px` on the grid: amplitudes per luma level and channel started from the
    no-codec transfer, then scaled by sqrt(target / measured) on the 4x scale (`--iters` passes);
    the grain is then the one whose full-resolution variances come closest (log error)."""
    import cv2
    import venue_measure
    S, _E = blur_modules(a.blur_tree)
    fit_d = json.load(open(a.fit, encoding="utf-8"))
    names = sorted(int(n[:6]) for n in os.listdir(a.renders) if n.endswith(".png"))
    clips = _clips_of(fit_d["noise_frames"], names)
    if a.clips and a.clips < len(clips):
        clips = [clips[i] for i in np.linspace(0, len(clips) - 1, a.clips).round().astype(int)]
    first = venue_measure.RunPoses(a.run).first
    want = {cf - first for _f, picked in clips for cf in picked}
    real = chroma_stats([im for _k, im in venue_measure.video_frames(os.path.join(a.run, "camera.mkv"), want)], S)
    print("chroma-fit: real", chroma_table(real), flush=True)
    lv = [lo for lo in CHROMA_LEVELS[:-1] if lo in real[4] and lo in real[1]]
    work = tempfile.mkdtemp(prefix="chroma_fit_", dir=a.scratch)

    def read(cf):
        return cv2.imread(os.path.join(a.renders, f"{cf:06d}.png"), cv2.IMREAD_COLOR)

    def measure_cn(cn):
        meas = []
        for j, (frames, picked) in enumerate(clips):
            sen = Sensor.load(a.fit, seed=1000 + j)
            sen.chroma_noise = cn
            cdir = os.path.join(work, f"c{j}")
            dec = encode_decode([sen.apply(read(cf)) for cf in frames], cdir)
            shutil.rmtree(cdir, ignore_errors=True)
            meas += [f for cf, f in zip(frames, dec) if cf in picked]
        return chroma_stats(meas, S)

    def err1(st):
        e = []
        for lo in lv:
            if lo in st[1]:
                for ch in (0, 1):
                    e.append(math.log(max(st[1][lo][ch], 1e-4) / real[1][lo][ch]))
        return float(np.sqrt(np.mean(np.square(e))))

    results = []
    try:
        for sig in a.grid:
            g4 = {0.5: 0.30, 0.7: 0.31, 1.0: 0.30, 1.4: 0.28, 2.0: 0.26}.get(sig, 0.3)   # no-codec 4x transfer, unit std
            cr = [math.sqrt(real[4][lo][0] / g4) for lo in lv]
            cb = [math.sqrt(real[4][lo][1] / g4) for lo in lv]
            for it in range(a.iters):
                cn = {"sigma_px": sig, "levels": [CN_LEVELS[CHROMA_LEVELS.index(lo)] for lo in lv], "cr_std": cr, "cb_std": cb}
                st = measure_cn(cn)
                print(f"chroma-fit: sigma {sig} pass {it}: {chroma_table(st)}; x1 log-rms {err1(st):.3f}", flush=True)
                for i, lo in enumerate(lv):
                    if lo in st[4]:
                        cr[i] *= math.sqrt(real[4][lo][0] / max(st[4][lo][0], 1e-4))
                        cb[i] *= math.sqrt(real[4][lo][1] / max(st[4][lo][1], 1e-4))
            cn = {"sigma_px": sig, "levels": [CN_LEVELS[CHROMA_LEVELS.index(lo)] for lo in lv],
                  "cr_std": [round(x, 3) for x in cr], "cb_std": [round(x, 3) for x in cb]}
            st = measure_cn(cn)
            results.append((err1(st), sig, cn, st))
            print(f"chroma-fit: sigma {sig} final: {chroma_table(st)}; x1 log-rms {err1(st):.3f}", flush=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    results.sort(key=lambda r: r[0])
    e, sig, cn, st = results[0]
    cn["fit"] = {"real": {str(k): v for k, v in real.items()}, "model": {str(k): v for k, v in st.items()},
                 "x1_log_rms": e, "grid": {str(r[1]): r[0] for r in results}, "clips": len(clips),
                 "through": "60-frame clips encoded as sim_run.encode (the clips understate a whole run's noise: check-run)"}
    print(json.dumps(cn))
    if a.write:
        fit_d["chroma_noise"] = cn
        with open(a.fit, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(fit_d, fh, indent=1)
    return cn


RGB_LEVELS = (6.0, 30.0, 54.0, 78.0, 102.0, 126.0, 150.0, 174.0)   # linear DN; above ~190 the flats are clipped sky


def channel_noise(frames_bgr, S, levels=RGB_LEVELS):
    """sensor.py's estimator on each channel alone (its own flattest half per 4-DN bin), the binned
    variance interpolated at `levels`: {"B", "G", "R"} -> [var]; and the pooled a (all three channels:
    the luma measure the fit's a_target is)."""
    lins = [to_linear(f).astype(np.float32) for f in frames_bgr]
    out = {}
    for c, key in enumerate("BGR"):
        m, v, _n = S.estimate_noise(stats=[S.image_patch_stats(x[..., c]) for x in lins])
        keep = m < 190.0
        out[key] = [float(x) for x in np.interp(levels, m[keep], v[keep])]
    m, v, n = S.estimate_noise(stats=[S.image_patch_stats(x) for x in lins])
    return out, S.fit_noise(m, v, n)[0]


def _stream_measure(frames_dir, fit_path, seed, workers, work, noise_frames, S):
    """The whole run through the sensor in `fit_path`, encoded as one stream as sim_run.py packages
    camera.mkv (nothing written but the stream), decoded on the fit's noise frames: (per-channel
    variances, pooled a, chroma stats)."""
    import multiprocessing as mp
    import sim_run
    import venue_measure
    names = sorted(n for n in os.listdir(frames_dir) if n.endswith(".png"))
    jobs = [(os.path.join(frames_dir, n), fit_path, seed * 1000003 + int(n[:6])) for n in names]
    frames = [(int(n[:6]), None, i / 30.0, None) for i, n in enumerate(names)]
    os.makedirs(work, exist_ok=True)
    mkv = os.path.join(work, "camera.mkv")
    with mp.get_context("fork").Pool(workers) as pool:
        sim_run.encode(frames, mkv, work, images=pool.imap(_sensor_frame, jobs, chunksize=4))
    first = int(names[0][:6])
    dec = [img for _k, img in venue_measure.video_frames(mkv, {cf - first for cf in noise_frames})]
    shutil.rmtree(work, ignore_errors=True)
    ch, a_pooled = channel_noise(dec, S)
    return ch, a_pooled, chroma_stats(dec, S)


def rgb_fit(a):
    """Per-channel noise by level (`rgb_noise`), fitted on WHOLE runs (each pass: the run through the
    model, encoded once, measured on the fit's 40 noise frames) against 0185's per-channel flats on
    the same frames; each pass scales every channel-level variance by target / measured (clamped to
    x4 either way). Writes a fit with a_pre 0, no chroma_noise and the rgb_noise table, and reports
    the three checks the table is judged by: the per-channel variances, Cr / Cb at full resolution
    (chroma_stats x1), and the pooled luma a against 0185's, each within `--tol`."""
    import venue_measure
    S, _E = blur_modules(a.blur_tree)
    base = json.load(open(a.fit, encoding="utf-8"))
    first = venue_measure.RunPoses(a.run).first
    real_frames = [im for _k, im in venue_measure.video_frames(os.path.join(a.run, "camera.mkv"),
                                                               {cf - first for cf in base["noise_frames"]})]
    real_ch, real_a = channel_noise(real_frames, S)
    real_cs = chroma_stats(real_frames, S)
    print(f"rgb-fit: real a {real_a:.5f}; per channel {json.dumps({k: [round(x, 3) for x in v] for k, v in real_ch.items()})}; "
          f"chroma {chroma_table(real_cs)}", flush=True)
    var = {k: [max(x, 1e-3) / a.transfer for x in v] for k, v in real_ch.items()}
    fit_d = dict(base)
    fit_d["a_pre"] = 0.0
    fit_d.pop("chroma_noise", None)
    hist = []
    for it in range(a.passes):
        fit_d["rgb_noise"] = {"sigma_px": a.sigma_px, "levels": list(RGB_LEVELS),
                              "var": {k: [round(x, 4) for x in v] for k, v in var.items()}}
        with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(fit_d, fh, indent=1)
        ch, am, cs = _stream_measure(a.frames, a.out, a.seed, a.workers, os.path.join(a.scratch, f"rgbfit_{it}"),
                                     base["noise_frames"], S)
        ratio = {k: [ch[k][i] / max(real_ch[k][i], 1e-6) for i in range(len(RGB_LEVELS))] for k in "BGR"}
        cr_cb = {lo: (cs[1][lo][0] / real_cs[1][lo][0], cs[1][lo][1] / real_cs[1][lo][1])
                 for lo in real_cs[1] if lo in cs[1]}
        ok_ch = all(abs(r - 1) <= a.tol for k in "BGR" for r in ratio[k])
        ok_cc = all(abs(r - 1) <= a.tol for v in cr_cb.values() for r in v)
        ok_a = abs(am / real_a - 1) <= a.tol
        hist.append({"pass": it, "var_pre": fit_d["rgb_noise"]["var"], "measured": ch, "a": am,
                     "chroma": {str(k): v for k, v in cs.items()}, "ratio_channels": ratio,
                     "ratio_cr_cb_x1": {str(k): v for k, v in cr_cb.items()}, "ok": [ok_ch, ok_cc, ok_a]})
        print(f"rgb-fit: pass {it}: a {am:.5f} ({am / real_a:.2f}x); channels/real "
              f"{json.dumps({k: [round(x, 2) for x in v] for k, v in ratio.items()})}; Cr/Cb x1 / real "
              f"{json.dumps({str(k): [round(x, 2) for x in v] for k, v in cr_cb.items()})}; within {a.tol:.0%}: "
              f"channels {ok_ch}, Cr/Cb {ok_cc}, a {ok_a}", flush=True)
        if ok_ch and ok_cc and ok_a:
            break
        if it < a.passes - 1:
            for k in "BGR":
                var[k] = [v * min(4.0, max(0.25, 1.0 / max(r, 1e-6))) for v, r in zip(var[k], ratio[k])]
    fit_d["rgb_noise"]["fit"] = {"real": {"channels": real_ch, "a": real_a, "chroma": {str(k): v for k, v in real_cs.items()}},
                                 "passes": hist, "tol": a.tol,
                                 "through": "whole runs, streamed and encoded as sim_run.py packages camera.mkv"}
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(fit_d, fh, indent=1)
    return fit_d


def measure_run(a):
    """A fit file on the whole run, streamed and encoded once, measured on the fit's noise frames
    against 0185 on the same frames: the pooled luma a, the per-channel variances by level and the
    chroma at both scales. Writes --out (json)."""
    import venue_measure
    S, _E = blur_modules(a.blur_tree)
    fit_d = json.load(open(a.fit, encoding="utf-8"))
    first = venue_measure.RunPoses(a.run).first
    real = [im for _k, im in venue_measure.video_frames(os.path.join(a.run, "camera.mkv"),
                                                        {cf - first for cf in fit_d["noise_frames"]})]
    real_ch, real_a = channel_noise(real, S)
    real_cs = chroma_stats(real, S)
    ch, am, cs = _stream_measure(a.frames, a.fit, a.seed, a.workers, os.path.join(a.scratch, "measure_run"),
                                 fit_d["noise_frames"], S)
    cr_cb = {str(lo): (cs[1][lo][0] / real_cs[1][lo][0], cs[1][lo][1] / real_cs[1][lo][1])
             for lo in real_cs[1] if lo in cs[1]}
    res = {"fit": a.fit, "a": am, "a_real": real_a, "channels": ch, "channels_real": real_ch,
           "chroma": {str(k): v for k, v in cs.items()}, "chroma_real": {str(k): v for k, v in real_cs.items()},
           "ratio_cr_cb_x1": cr_cb}
    print(f"sensor_sim: measure-run: a {am:.5f} (0185 {real_a:.5f}, {am / real_a:.2f}x); Cr/Cb x1 / 0185 "
          f"{json.dumps({k: [round(x, 2) for x in v] for k, v in cr_cb.items()})}; chroma {chroma_table(cs)}")
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    return res


def measure_package(a):
    """A sim package ALREADY made (sim_run.py mirror's camera.mkv: the camera stage's, say, which
    has its own sensor) measured as measure-run measures: the pooled luma a, the per-channel
    variances by level and the chroma, on --fit's noise frames, against 0185's same frames."""
    import venue_measure
    S, _E = blur_modules(a.blur_tree)
    fit_d = json.load(open(a.fit, encoding="utf-8"))
    first = venue_measure.RunPoses(a.run).first
    want = {cf - first for cf in fit_d["noise_frames"]}
    real = [im for _k, im in venue_measure.video_frames(os.path.join(a.run, "camera.mkv"), want)]
    sim = [im for _k, im in venue_measure.video_frames(os.path.join(a.package, "camera.mkv"), want)]
    real_ch, real_a = channel_noise(real, S)
    ch, am = channel_noise(sim, S)
    real_cs, cs = chroma_stats(real, S), chroma_stats(sim, S)
    cr_cb = {str(lo): (cs[1][lo][0] / real_cs[1][lo][0], cs[1][lo][1] / real_cs[1][lo][1])
             for lo in real_cs[1] if lo in cs[1]}
    res = {"package": a.package, "frames": len(sim), "a": am, "a_real": real_a, "channels": ch, "channels_real": real_ch,
           "chroma": {str(k): v for k, v in cs.items()}, "chroma_real": {str(k): v for k, v in real_cs.items()},
           "ratio_cr_cb_x1": cr_cb}
    print(f"sensor_sim: measure-package: {len(sim)} frames, a {am:.5f} (0185 {real_a:.5f}, {am / real_a:.2f}x); "
          f"channels / 0185 {json.dumps({k: [round(x / max(y, 1e-9), 2) for x, y in zip(ch[k], real_ch[k])] for k in 'BGR'})}; "
          f"Cr/Cb x1 / 0185 {json.dumps({k: [round(x, 2) for x in v] for k, v in cr_cb.items()})}")
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    return res


def apply_dir(a):
    """The fitted sensor on a directory of render_poses.py pictures (already blurred or sharp): the same
    as render_poses.py --sensor, after the fact (the 8-bit round trip between costs < 0.5 DN)."""
    import cv2
    os.makedirs(a.out, exist_ok=True)
    names = sorted(n for n in os.listdir(a.frames) if n.endswith(".png"))
    k, m = (int(x) for x in a.part.split("/"))
    names = names[k::m]                              # workers in parallel: --part 0/3, 1/3, 2/3
    for i, n in enumerate(names):
        cf = int(n[:6])
        dst = os.path.join(a.out, n)
        if os.path.exists(dst):
            continue
        sen = Sensor.load(a.fit, seed=a.seed * 1000003 + cf)        # a seed per frame: reproducible, resumable
        cv2.imwrite(dst, sen.apply(cv2.imread(os.path.join(a.frames, n))))
        if i % 500 == 0:
            print(f"sensor_sim: {i}/{len(names)}", flush=True)
    print(f"sensor_sim: {len(names)} pictures through {a.fit} -> {a.out}")


def _apply_one(job):
    import cv2
    src, dst, fit_path, a_pre, seed = job
    sen = Sensor.load(fit_path, seed=seed)
    if a_pre is not None:
        sen.a = a_pre
    cv2.imwrite(dst, sen.apply(cv2.imread(src)))
    return dst


def run_check(a):
    """The whole run through the model at a trial a_pre, encoded as ONE stream the way sim_run.py
    packages camera.mkv, and measured on the fit's noise frames in order. The clips the fit encodes
    understate what a whole run keeps (most likely x264's rate control, which settles over hundreds of frames and, on
    the sim's simple pictures, at a lower quantiser; not checked) (0185's frames
    at a_pre 0.433: clips 0.0044, the packaged run 0.0089)."""
    import multiprocessing as mp
    import venue_measure
    S, _E = blur_modules(a.blur_tree)
    fit_d = json.load(open(a.fit, encoding="utf-8"))
    names = sorted(n for n in os.listdir(a.frames) if n.endswith(".png"))
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    jobs = [(os.path.join(a.frames, n), os.path.join(a.out, "frames", n), a.fit, a.a_pre, a.seed * 1000003 + int(n[:6]))
            for n in names]
    with mp.Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_apply_one, jobs, chunksize=8)):
            if i % 1000 == 0:
                print(f"sensor_sim: {i}/{len(jobs)}", flush=True)
    frames = [(int(n[:6]), None, i / 30.0, os.path.join(a.out, "frames", n)) for i, n in enumerate(names)]
    import sim_run
    mkv = os.path.join(a.out, "camera.mkv")
    sim_run.encode(frames, mkv, os.path.join(a.out, "enc"))
    shutil.rmtree(os.path.join(a.out, "enc"), ignore_errors=True)
    if not a.keep_frames:
        shutil.rmtree(os.path.join(a.out, "frames"), ignore_errors=True)    # ~18 GB of noisy PNGs; the mkv stays
    first = int(names[0][:6])
    want = {cf - first for cf in fit_d["noise_frames"]}
    dec = [img for _k, img in venue_measure.video_frames(mkv, want)]
    am, bm = noise_a(dec, S)
    res = {"a_pre": a.a_pre if a.a_pre is not None else fit_d["a_pre"], "a": am, "b": bm, "n_frames": len(dec),
           "target": fit_d.get("a_target"), "frames": a.frames}
    print(json.dumps(res))
    with open(os.path.join(a.out, "check.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    return res


def _sensor_frame(job):
    import cv2
    src, fit_path, seed = job
    return Sensor.load(fit_path, seed=seed).apply(cv2.imread(src))


def package(a):
    """The whole run through the model, streamed into sim_run.mirror (no PNGs written): the package
    a run gets after a sensor change, and its measurement on the fit's noise frames (luma a, chroma)."""
    import multiprocessing as mp
    import sim_run
    import venue_measure
    S, _E = blur_modules(a.blur_tree)
    fit_d = json.load(open(a.fit, encoding="utf-8"))
    names = sorted(n for n in os.listdir(a.frames) if n.endswith(".png"))
    jobs = [(os.path.join(a.frames, n), a.fit, a.seed * 1000003 + int(n[:6])) for n in names]

    def images(pool):
        for i, img in enumerate(pool.imap(_sensor_frame, jobs, chunksize=4)):
            if i % 1000 == 0:
                print(f"sensor_sim: {i}/{len(jobs)}", flush=True)
            yield img
    m = argparse.Namespace(real=a.run, frames=a.frames, scenario=a.scenario, number=a.number, copy=a.copy,
                           flightlogs=None, frames_note=f"sensor_sim.py package: {os.path.abspath(a.frames)} through {a.fit}")
    with mp.get_context("fork").Pool(a.workers) as pool:
        dest = sim_run.mirror(m, images=images(pool))
    first = int(names[0][:6])
    want = {cf - first for cf in fit_d["noise_frames"]}
    dec = [img for _k, img in venue_measure.video_frames(os.path.join(dest, "camera.mkv"), want)]
    am, bm = noise_a(dec, S)
    st = chroma_stats(dec, S)
    print(f"sensor_sim: package {dest}: luma a {am:.5f} (target {fit_d.get('a_target')}); chroma {chroma_table(st)}")
    with open(os.path.join(dest, "sensor_check.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"a": am, "b": bm, "chroma": {str(k): v for k, v in st.items()}, "n_frames": len(dec)}, fh, indent=1)
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--renders", required=True, help="render_poses.py frames/ (sharp, no sensor)")
    f.add_argument("--labels", required=True)
    f.add_argument("--run", required=True, help="the flown run the renders follow (its est.csv: which frames are at rest)")
    f.add_argument("--out", default=FIT_FILE)
    f.add_argument("--width", type=float, default=REST_WIDTH_0185)
    f.add_argument("--clips", type=int, default=10, help="noise clips over the run (4 frames measured in each)")
    f.add_argument("--a-target", type=float, default=0.0, help="the recorded a to reach (default: 0185 on the same frames)")
    f.add_argument("--rest-clips", type=int, default=4)
    f.add_argument("--iters", type=int, default=12)
    f.add_argument("--resume-from", default=None, help="an earlier fit's json: skip to stage 3")
    f.add_argument("--psf", type=float, default=None, help="skip stage 1 at this PSF sigma (with --a-pre)")
    f.add_argument("--a-pre", type=float, default=0.433, help="stage 2's first a_pre with --psf")
    f.add_argument("--blur-tree", default=BLUR_TREE)
    f.add_argument("--scratch", default=None, help="where the fit's temporaries go (deleted when it ends; default the system's temp)")
    p = sub.add_parser("apply", help="the fitted sensor on a directory of pictures")
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fit", default=FIT_FILE)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--part", default="0/1", help="k/m: every m-th picture from the k-th (parallel workers)")
    c = sub.add_parser("check-run", help="the whole run through the model at a trial a_pre, packaged and measured")
    c.add_argument("--frames", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--fit", default=FIT_FILE)
    c.add_argument("--a-pre", type=float, default=None)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--keep-frames", action="store_true", help="keep the pictures (to package them with sim_run.py mirror)")
    c.add_argument("--blur-tree", default=BLUR_TREE)
    q = sub.add_parser("chroma-fit", help="the chroma noise's grain and amplitude against 0185's flats, through the codec")
    q.add_argument("--renders", required=True, help="the sim frames the fit's noise frames come from (render_poses frames/)")
    q.add_argument("--run", required=True)
    q.add_argument("--fit", default=FIT_FILE)
    q.add_argument("--grid", type=float, nargs="+", default=[0.7, 1.0, 1.4])
    q.add_argument("--iters", type=int, default=2)
    q.add_argument("--clips", type=int, default=0, help="use N of the fit's 10 noise clips, evenly (0: all)")
    q.add_argument("--write", action="store_true", help="write the best into --fit's chroma_noise")
    q.add_argument("--scratch", default=None)
    q.add_argument("--blur-tree", default=BLUR_TREE)
    g = sub.add_parser("rgb-fit", help="per-channel noise by level, fitted on whole runs against 0185's per-channel flats")
    g.add_argument("--frames", required=True, help="render_poses.py frames/ (no sensor)")
    g.add_argument("--run", required=True)
    g.add_argument("--fit", default=FIT_FILE, help="the base fit (PSF, chroma blur, noise frames)")
    g.add_argument("--out", required=True, help="the fit file written (a_pre 0, no chroma_noise, rgb_noise)")
    g.add_argument("--passes", type=int, default=3)
    g.add_argument("--transfer", type=float, default=0.3, help="first guess of the variance fraction the codec keeps")
    g.add_argument("--sigma-px", type=float, default=0.7, help="the noise's grain")
    g.add_argument("--tol", type=float, default=0.2)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--scratch", required=True)
    g.add_argument("--blur-tree", default=BLUR_TREE)
    w = sub.add_parser("measure-run", help="a fit on the whole run, encoded once, measured against 0185 (a, channels, chroma)")
    w.add_argument("--frames", required=True, help="render_poses.py frames/ (no sensor)")
    w.add_argument("--run", required=True)
    w.add_argument("--fit", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--workers", type=int, default=4)
    w.add_argument("--scratch", required=True)
    w.add_argument("--blur-tree", default=BLUR_TREE)
    mp_ = sub.add_parser("measure-package", help="a package already made (its camera.mkv) measured against 0185 as measure-run does")
    mp_.add_argument("--package", required=True, help="the sim run directory (camera.mkv)")
    mp_.add_argument("--run", required=True)
    mp_.add_argument("--fit", default=FIT_FILE, help="whose noise_frames are measured")
    mp_.add_argument("--out", required=True)
    mp_.add_argument("--blur-tree", default=BLUR_TREE)
    k = sub.add_parser("package", help="the whole run through the model streamed into a sim_run mirror, then measured")
    k.add_argument("--frames", required=True, help="render_poses.py frames/ (no sensor)")
    k.add_argument("--run", required=True)
    k.add_argument("--scenario", required=True)
    k.add_argument("--number", type=int, required=True)
    k.add_argument("--fit", default=FIT_FILE)
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--workers", type=int, default=4)
    k.add_argument("--copy", nargs="*", default=[])
    k.add_argument("--blur-tree", default=BLUR_TREE)
    a = ap.parse_args(argv)
    if a.cmd == "package":
        package(a)
    elif a.cmd == "chroma-fit":
        chroma_fit(a)
    elif a.cmd == "rgb-fit":
        rgb_fit(a)
    elif a.cmd == "measure-run":
        measure_run(a)
    elif a.cmd == "measure-package":
        measure_package(a)
    elif a.cmd == "fit":
        fit(a)
    elif a.cmd == "check-run":
        run_check(a)
    else:
        apply_dir(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
