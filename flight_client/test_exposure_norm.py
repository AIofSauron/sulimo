#!/usr/bin/env python3
"""DET_V3_EXPOSURE_NORM (native/detector_v2/exposure_norm.hpp, gate_detector.exposure_normalise; docs/V3_EXPOSURE.md).

    python3 -s flight_client/test_exposure_norm.py            (or under pytest)

1. The numbers, both modes: global scales a frame of brightness b > ref by ref / b (entry v -> floor(v * ref / b + 0.5));
   local divides a bright plateau down to ref and leaves a dark one alone; a frame under ref, or under `above`, comes
   back as the SAME object (no copy), so every per-frame memo keyed on the frame is untouched; so does a frame whose
   mean brightness is not under `below` (DET_V3_EXPOSURE_NORM_BELOW).
2. The Python reference and the C++ give the same bytes and the same gain on every frame of a brightness ladder.
3. The flight path: on a bright 0185 variant (ex16_dim, 16 ms in a dim venue; its smoothed brightness map peaks at
   193-246 against 0185's 175) the worker's frame (the GateDetector class, detect() + observe_all()) and the ROS
   node's FrameDriver publish the same sightings bit for bit with V3's values ON (through
   test_frame_driver_native.py, which applies the parameters to both), and the arm changes what is published there
   (so 3 can fail): measured on 36 frames, 131 sightings with the arm off, 208 with it on, both sides alike.
4. DET_V3_WARM_FALLBACK's recolouring (warm_recolour, docs/V3_EXPOSURE.md section 7): the Python reference and the C++
   give the same bytes; only the clipped warm pixels change (G := B), and a frame whose smoothed map does not peak
   above `above`, or that has no such pixel, comes back as the same object.
5. DET_V3_WARM_FALLBACK's flight path: on ex16_mixed (camera frames 3400-3700, where the fallback publishes) the worker's
   frame and the FrameDriver publish the same sightings bit for bit with the fallback on, and it changes what is
   published there: measured on 33 frames, 63 sightings with it off, 59 with it on.
Skips without the native module (WSL / the board: native/build.sh detector_v2).
"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(REPO, "onboard"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import _gate_v2_native as N
    SKIP = None if hasattr(N, "exposure_normalise") else "_gate_v2_native has no exposure_normalise: rebuild"
except ImportError as e:
    N, SKIP = None, str(e)
if SKIP and "pytest" in sys.modules:
    import pytest
    pytest.skip(SKIP, allow_module_level=True)

# a stored 0185 variant brighter than ref on most frames (the indoor exposure set, tools/learned/train/make_exposure_variants.py)
EXPECT_SCALED = {False: 19, True: 20}   # frames of the ladder scaled (global: b > 80; local: the map's max > 80), measured
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import localcfg  # noqa: E402

# where this machine keeps the variant: local.yaml's expvar (the environment's AIGP_EXPVAR until 2026-11-11)
EXPVAR = os.path.expanduser(localcfg.get("expvar", "~/sim90_work/expvar/var"))


def _ref_mod():
    """gate_detector's two module functions without importing gate_detector (which binds the whole parameter set)."""
    import ast
    import math
    import cv2
    src = open(os.path.join(HERE, "gate_detector.py"), encoding="utf-8").read()
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("frame_brightness", "exposure_normalise",
                                                                                    "smoothed_peak", "warm_recolour")]
    assert len(keep) == 4, [n.name for n in keep]
    ns = {"np": np, "cv2": cv2, "math": math}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "gate_detector.py", "exec"), ns)
    return ns


def test_numbers_global():
    R = _ref_mod()
    img = np.full((540, 960, 3), 160, np.uint8)
    img[0, 0] = (255, 255, 255)                     # on the grid: b is computed below, not assumed
    b = R["frame_brightness"](img)
    n = len(range(0, 540, 4)) * len(range(0, 960, 4))
    assert b == (160.0 * (n - 1) + 255.0) / n, (b, n)
    out, g = R["exposure_normalise"](img, 80.0, local=False)
    assert abs(g - 80.0 / b) < 1e-15, (g, 80.0 / b)
    assert out[1, 1, 0] == int(np.floor(160 * g + 0.5)) == 80, out[1, 1]     # 160 * 0.49999 = 79.998 -> 80
    assert out[0, 0, 0] == int(np.floor(255 * g + 0.5)) == 127, out[0, 0]    # 127.49 -> 127
    dark = np.full((540, 960, 3), 80, np.uint8)
    same, g1 = R["exposure_normalise"](dark, 80.0, local=False)  # b == ref: not brighter -> the same object
    assert same is dark and g1 == 1.0
    if N is not None:
        same_c, gc = N.exposure_normalise(dark, 80.0, False, 60.0, 4)
        assert same_c is dark and gc == 1.0, "the C++ must hand the input object back when the gain is 1"


def test_numbers_local():
    R = _ref_mod()
    img = np.full((540, 960, 3), 160, np.uint8)     # uniformly twice the reference: every pixel halved
    out, g = R["exposure_normalise"](img, 80.0)
    assert abs(g - 0.5) < 1e-6 and (out == 80).all(), (g, np.unique(out))
    half = np.full((540, 960, 3), 40, np.uint8)     # left half 200, right half 40 (the light pool of a spotlight)
    half[:, :480] = 200
    out, g = R["exposure_normalise"](half, 80.0)
    assert abs(g - 80.0 / 200.0) < 1e-6, g          # the left plateau is divided by 2.5
    assert (out[:, :200] == 80).all(), np.unique(out[:, :200])     # 200 / 2.5, more than 4 sigma from the step
    assert (out[:, 760:] == 40).all(), np.unique(out[:, 760:])     # the dark half is never brightened or touched
    dark = np.full((540, 960, 3), 80, np.uint8)
    same, g1 = R["exposure_normalise"](dark, 80.0)
    assert same is dark and g1 == 1.0
    if N is not None:
        same_c, gc = N.exposure_normalise(dark, 80.0, True, 60.0, 4)
        assert same_c is dark and gc == 1.0


def test_python_equals_cpp():
    if N is None:
        import pytest
        pytest.skip(SKIP)
    R = _ref_mod()
    rng = np.random.default_rng(7)
    n_scaled = {True: 0, False: 0}
    for k in range(24):
        base = rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8)
        gain = 0.15 + 0.08 * k                       # a ladder of brightness: b 28.3 (k 0) to 247.0 (k 23)
        img = np.clip(base.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        img[:, :300] //= 3                           # a darker band, so the local map is not flat
        assert R["frame_brightness"](img) == N.frame_brightness(img, 4), k
        for local in (False, True):
            py, gp = R["exposure_normalise"](img, 80.0, local)
            cc, gc = N.exposure_normalise(img, 80.0, local, 60.0, 4)
            assert abs(gp - gc) < 1e-12, (k, local, gp, gc)
            assert np.array_equal(py, cc), (k, local, int((py != cc).sum()))
            n_scaled[local] += gp < 1.0
            py, gp = R["exposure_normalise"](img, 80.0, local, 60.0, 4, 0.0, 128.0)    # with the ceiling (V3's)
            cc, gc = N.exposure_normalise(img, 80.0, local, 60.0, 4, 0.0, 128.0)
            assert abs(gp - gc) < 1e-12 and np.array_equal(py, cc), (k, local, gp, gc)
    assert n_scaled == EXPECT_SCALED, n_scaled
    img = np.full((540, 960, 3), 100, np.uint8)      # the trigger: brighter than ref (80) but not than `above` (120)
    for local in (False, True):
        same, g = N.exposure_normalise(img, 80.0, local, 60.0, 4, 120.0)
        same_py, g_py = R["exposure_normalise"](img, 80.0, local, 60.0, 4, 120.0)
        assert same is img and g == 1.0 and same_py is img and g_py == 1.0, (local, g, g_py)
        out, g = N.exposure_normalise(img, 80.0, local, 60.0, 4, 99.0)   # above 99 < 100: scaled to ref, not to `above`
        assert abs(g - 0.8) < 1e-6 and (out == 80).all(), (local, g, np.unique(out))
        # DET_V3_EXPOSURE_NORM_BELOW: a frame whose mean brightness (100) is not under the ceiling is left alone
        for below, scaled in ((100.0, False), (101.0, True), (0.0, True)):
            out, g = N.exposure_normalise(img, 80.0, local, 60.0, 4, 0.0, below)
            out_py, g_py = R["exposure_normalise"](img, 80.0, local, 60.0, 4, 0.0, below)
            assert (g < 1.0) == scaled and abs(g - g_py) < 1e-6 and np.array_equal(out, out_py), (local, below, g, g_py)
            assert scaled or (out is img and out_py is img), (local, below)


def test_warm_recolour_python_equals_cpp():
    if N is None or not hasattr(N, "warm_recolour"):
        import pytest
        pytest.skip(SKIP or "_gate_v2_native has no warm_recolour: rebuild")
    R = _ref_mod()
    rng = np.random.default_rng(11)
    n_used = 0
    for k in range(12):
        img = rng.integers(0, 256, size=(540, 960, 3), dtype=np.uint8)
        img[:, :300] //= 2 + k % 3                   # a darker band, so the map is not flat
        img[200:260, 400:600] = (40 + 5 * k, 200, 255)   # a ring clipped to orange (B, G, R)
        for above in (100.0, 185.0, 255.0):
            assert abs(R["smoothed_peak"](img, 60.0) - N.smoothed_peak(img, 60.0)) < 1e-3, k
            py, up = R["warm_recolour"](img, above)
            cc, uc = N.warm_recolour(img, above)
            assert up == uc and np.array_equal(py, cc), (k, above, up, uc)
            if not uc:
                assert cc is img and py is img, (k, above)
                continue
            n_used += 1
            m = (img[..., 2] >= 250) & (img[..., 1] >= 150) & (img[..., 1].astype(int) - img[..., 0] >= 80)
            assert np.array_equal(cc[..., 1][m], img[..., 0][m]) and np.array_equal(cc[~m], img[~m]), k
    assert n_used > 0
    flat = np.full((540, 960, 3), 255, np.uint8)     # bright, but white: nothing warm-clipped
    out, used = N.warm_recolour(flat, 100.0)
    assert out is flat and not used


def _harness(params, variant, start, frames):
    args = [sys.executable, "-s", os.path.join(HERE, "test_frame_driver_native.py"), "--variant", variant,
            "--start", str(start), "--frames", str(frames)]
    for k, v in params.items():
        args += ["--param", "%s=%s" % (k, v)]
    return subprocess.run(args, capture_output=True, text=True, timeout=3600)


def test_worker_and_driver_agree_on_a_bright_variant():
    v = os.path.join(EXPVAR, "ex16_dim")
    if N is None or not os.path.isdir(v):
        import pytest
        pytest.skip(SKIP or "no %s (AIGP_EXPVAR)" % v)
    on = _harness({"DET_V3_EXPOSURE_NORM": 1, "DET_V3_EXPOSURE_NORM_MODE": "local", "DET_V3_EXPOSURE_NORM_REF": 80,
                   "DET_V3_EXPOSURE_NORM_SIGMA_PX": 60, "DET_V3_EXPOSURE_NORM_ABOVE": 185,
                   "DET_V3_EXPOSURE_NORM_BELOW": 128}, v, 75, 600)   # V3's values
    assert on.returncode == 0 and "ALL SAME" in on.stdout, on.stdout[-2000:] + on.stderr[-2000:]
    off = _harness({"DET_V3_EXPOSURE_NORM": 0}, v, 75, 600)
    assert off.returncode == 0 and "ALL SAME" in off.stdout, off.stdout[-2000:] + off.stderr[-2000:]
    s_on = on.stdout.split(" sightings")[0].split()[-1]
    s_off = off.stdout.split(" sightings")[0].split()[-1]
    c_on = on.stdout.split("compared: ")[1].split("\n")[0]
    c_off = off.stdout.split("compared: ")[1].split("\n")[0]
    assert (s_on, c_on) != (s_off, c_off), "the arm changed nothing on a frame set brighter than its reference: %s" % c_on
    n_fr = on.stdout.split(" frames from")[0].split()[-1]
    print("ex16_dim, %s frames: arm off %s sightings (%s); on %s (%s)" % (n_fr, s_off, c_off, s_on, c_on))


def test_worker_and_driver_agree_with_the_warm_fallback():
    v = os.path.join(EXPVAR, "ex16_mixed")
    if N is None or not hasattr(N, "warm_recolour") or not os.path.isdir(v):
        import pytest
        pytest.skip(SKIP or "no warm_recolour, or no %s (AIGP_EXPVAR)" % v)
    v3 = {"DET_V3_EXPOSURE_NORM": 1, "DET_V3_EXPOSURE_NORM_ABOVE": 185, "DET_V3_EXPOSURE_NORM_BELOW": 128}
    on = _harness(dict(v3, DET_V3_WARM_FALLBACK=1), v, 3400, 300)
    assert on.returncode == 0 and "ALL SAME" in on.stdout, on.stdout[-2000:] + on.stderr[-2000:]
    off = _harness(dict(v3, DET_V3_WARM_FALLBACK=0), v, 3400, 300)
    assert off.returncode == 0 and "ALL SAME" in off.stdout, off.stdout[-2000:] + off.stderr[-2000:]
    c_on = on.stdout.split("compared: ")[1].split("\n")[0]
    c_off = off.stdout.split("compared: ")[1].split("\n")[0]
    assert c_on != c_off, "the warm fallback changed nothing on ex16_mixed 3400-3700: %s" % c_on
    print("ex16_mixed 3400-3700: warm fallback off %s; on %s" % (c_off, c_on))


if __name__ == "__main__":
    if SKIP:
        print("SKIP:", SKIP)
        sys.exit(0)
    test_numbers_global()
    test_numbers_local()
    test_python_equals_cpp()
    test_warm_recolour_python_equals_cpp()
    test_worker_and_driver_agree_on_a_bright_variant()
    test_worker_and_driver_agree_with_the_warm_fallback()
    print("PASS")
