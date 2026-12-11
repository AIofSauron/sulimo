"""The native gate detector (DET_NATIVE, flight_client/gate_native.py, native/detector) against
the Python reference on rendered gates, and the switch itself.

    python3 flight_client/test_gate_native.py        # plain script, no pytest needed

Where cv2 and the native module run the same OpenCV (the laptop's system python3-opencv 4.5.4:
python3 -s; the boards' NVIDIA 4.8.0) every Detection, GateObservation and
map_fusion.Sighting must be IDENTICAL, float for float. With another cv2 (pip's opencv 5.0)
the scenes are compared with a tolerance and the discrete fields reported, not required.
The recorded-run check is tools/native/detector_equiv.py. Skips (passes) when the native
module is not built.

Copied into this repository from the old one (afecd4d) on 2026-09-24: the C++ classical
cascade is half of the V1pV2 detector that flew 0185. Linux-only in practice -- the module is
built on the board or under WSL (native/build.sh detector); on a laptop without it the script
prints SKIP and exits 0. The calibration is gollum's, the one carried here.
"""
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import params                                          # noqa: E402
if params.get("AIGP_DRONE", live=True) is None:        # gollum: the one calibration in this repository
    params.override({"AIGP_DRONE": "gollum"}, "test: test_gate_native")
params.override({"DET_CAMERA_TILT_DEG": 0.0}, "test_gate_native")

import cv2  # noqa: E402

import gate_detector as gd  # noqa: E402
import gate_native  # noqa: E402
import map_fusion  # noqa: E402

fails = []


def check(cond, name, detail=""):
    print(("PASS " if cond else "FAIL ") + name + ("  " + str(detail) if detail != "" else ""))
    if not cond:
        fails.append(name)


try:
    import _gate_native
except ImportError as e:
    print("SKIP: the native detector is not built (native/build.sh detector): %s" % e)
    sys.exit(0)

SAME_CV = cv2.__version__ == _gate_native.OPENCV_VERSION
print("cv2 %s, native OpenCV %s, numpy %s: %s" % (cv2.__version__, _gate_native.OPENCV_VERSION, np.__version__,
                                                  "exact comparison" if SAME_CV else "tolerance comparison"))


# ------------------------------------------------------------------ scenes --
def render(range_m, lateral_m=0.0, height_m=0.0, yaw_deg=0.0, size=None, beam=False, extra=()):
    """A red gate (outer ring, dark opening) in front of the camera, projected through the
    calibration in force (distortion included); `extra` adds solid red rectangles."""
    W, H = size or (gd.IMG_W, gd.IMG_H)
    img = np.full((H, W, 3), 40, np.uint8)
    img[:, :, 1] = 46
    phi = math.radians(yaw_deg)
    right = np.array([-math.sin(phi), math.cos(phi), 0.0])
    down = np.array([0.0, 0.0, 1.0])
    centre = np.array([range_m, lateral_m, -height_m])
    SHIFT = 4

    def square(half, n_side=64):
        corners = [centre + sx * half * right + sz * half * down for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        pts = []
        for i in range(4):
            a, b = corners[i], corners[(i + 1) % 4]
            pts += [a + (b - a) * t for t in np.linspace(0.0, 1.0, n_side, endpoint=False)]
        cam = np.array([[p[1], p[2], p[0]] for p in pts])
        px, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), gd.CAMERA_MATRIX, gd._dist())
        return np.round(px.reshape(-1, 2) * (1 << SHIFT)).astype(np.int32)

    if range_m > 0:
        cv2.fillPoly(img, [square(gd.GATE_HALF_SIZE_M)], (20, 30, 225), lineType=cv2.LINE_AA, shift=SHIFT)
        cv2.fillPoly(img, [square(gd.GATE_INNER_HALF_M)], (40, 46, 40), lineType=cv2.LINE_AA, shift=SHIFT)
    for (x, y, w, h) in extra:
        cv2.rectangle(img, (x, y), (x + w, y + h), (25, 30, 215), -1)
    if beam:
        cv2.rectangle(img, (W // 2 - 6, H // 3), (W // 2 + 6, H - 1), (230, 60, 40), -1)
    return cv2.GaussianBlur(img, (0, 0), 1.2)


s = gd.IMG_W / 1920.0
SCENES = {
    "far gate 25 m": render(25.0, 1.0, 0.5),
    "mid gate 9 m, yawed 25 deg": render(9.0, -0.8, 0.3, 25.0),
    "gate 5 m + solid red box + speck": render(5.0, 0.3, 0.1, extra=[(int(60 * s), int(80 * s), int(120 * s), int(110 * s)),
                                                                       (int(1500 * s), int(200 * s), 8, 8)]),
    "near gate 3 m (outer clipped)": render(3.0, -0.2, 0.0),
    "near gate 2.2 m, off-axis": render(2.2, 0.9, 0.4),
    "partial 1.63 m": render(1.63, 0.0, 0.25),
    "very near 1.2 m + beam": render(1.2, 0.5, -0.3, beam=True),
    "empty": render(-1.0),
}


# ------------------------------------------------------------ comparison --
def same(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            return False
        if a.dtype.kind == "f" or b.dtype.kind == "f":
            return (bool(np.array_equal(a, b, equal_nan=True)) if tol == 0
                    else bool(np.allclose(a, b, rtol=tol, atol=tol, equal_nan=True)))
        return bool(np.array_equal(a, b))
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b) and (tol > 0 or type(a) is type(b))
        if tol == 0:
            return type(a) is type(b) and a == b
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    return type(a) is type(b) and a == b


def diff_fields(a, b, fields, tol):
    return [f for f in fields if not same(getattr(a, f), getattr(b, f), tol)]


DET_F = ("bbox_xyxy", "confidence", "label", "area", "contour", "clipped", "holes", "opening_ok")
OBS_F = tuple(gd.GateObservation.__dataclass_fields__)
SIGHT_F = map_fusion.Sighting.__slots__

PyDet = getattr(gd, "_PyGateDetector", gd.GateDetector)
NatDet = gate_native.native_class(gd)
py, nat = PyDet(), NatDet()
tol = 0.0 if SAME_CV else 1e-6
methods = set()
for name, img in SCENES.items():
    dp, dn = py.detect(img), nat.detect(img)
    bad = [] if len(dp) == len(dn) else ["count %d vs %d" % (len(dp), len(dn))]
    for a, b in zip(dp, dn):
        bad += diff_fields(a, b, DET_F, 0.0)
    if dp and dn:
        bad += [] if np.array_equal(dp[0].mask, dn[0].mask) else ["mask"]
    op, on = py.observe_all(dp, img_bgr=img), nat.observe_all(dn, img_bgr=img)
    bad += [] if len(op) == len(on) else ["observe_all count %d vs %d" % (len(op), len(on))]
    for a, b in zip(op, on):
        methods.add(a.method)
        bad += ["obs." + f for f in diff_fields(a, b, OBS_F, tol)]
        sa = map_fusion.Sighting.from_observation(a, 1.0)
        sb = map_fusion.Sighting.from_observation(b, 1.0)
        bad += ["sighting." + f for f in diff_fields(sa, sb, SIGHT_F, tol)]
    for a, b in zip(dp, dn):
        ia, ib = py._observe_impl(a, img_bgr=img), nat._observe_impl(b, img_bgr=img)
        if (ia is None) != (ib is None):
            bad.append("_observe_impl None")
        elif ia is not None:
            methods.add(ia.method)
            bad += ["impl." + f for f in diff_fields(ia, ib, OBS_F, tol)]
    detail = "%d blobs, %d published: %s" % (len(dp), len(op), ", ".join(o.method for o in op) or "-")
    if SAME_CV:
        check(not bad, "scene %s: identical" % name, detail if not bad else "%s DIFFER: %s" % (detail, bad[:6]))
    else:
        print("INFO scene %s: %s%s" % (name, detail, "" if not bad else "  differs (other OpenCV): %s" % bad[:6]))
print("     methods seen: %s" % ", ".join(sorted(methods)))
if SAME_CV:
    check(any(m.endswith("+solvepnp") and "inner" not in m for m in methods) and "hsv+inner-solvepnp" in methods
          and "hsv+partial" in methods and any(m.endswith("bbox-only") for m in methods),
          "the scenes exercise the outer, inner, partial and bbox paths", sorted(methods))

# ------------------------------------------------ module-level functions --
def check_same(cond, name, detail=""):
    if SAME_CV:
        check(cond, name, detail)
    else:
        print("INFO %s: %s  %s" % (name, "same" if cond else "differs (other OpenCV)", detail))


img = SCENES["near gate 3 m (outer clipped)"]
d = max(py.detect(img), key=lambda x: x.area)
a = gate_native._PY.get("_inner_opening_corners", gd._inner_opening_corners)(img, d.bbox_xyxy)
b = gate_native.inner_opening_corners(img, d.bbox_xyxy)
check_same(a is not None and same(a, b, tol), "_inner_opening_corners: native == Python",
           "" if a is None or b is None else "max %.2g px" % float(np.max(np.abs(np.asarray(a) - np.asarray(b)))))
img = SCENES["partial 1.63 m"]
dets = py.detect(img)
a = gate_native._PY.get("partial_lines", gd.partial_lines)(img, dets)
b = gate_native.partial_lines(img, dets)
okl = a[0] is not None and b[0] is not None and sorted(a[0]) == sorted(b[0]) and a[1] == b[1] and all(
    same(a[0][k][f], b[0][k][f], tol) for k in a[0] for f in ("p0", "v", "rms", "n", "len"))
check_same(okl, "partial_lines: native == Python", sorted(a[0] or ()))

# ------------------------------------------------ DET_VERIFIED_ONLY skip --
img = SCENES["far gate 25 m"]
small = [x for x in nat.detect(img) if not x.clipped and x.opening_ok is not True and (x.area or 0) < gd.DET_BEARING_MIN_AREA_PX]
if gd.DET_VERIFIED_ONLY and small:
    x = small[0]
    check(nat.observe(x, img_bgr=img) is None and py.observe(x, img_bgr=img) is None
          and nat._observe_impl(x, img_bgr=img) is not None,
          "a blob verification would refuse: observe() None both ways, _observe_impl still measures it")

# ------------------------------------------------------ the observe budget --
img = SCENES["gate 5 m + solid red box + speck"]
dets = nat.detect(img)
if len(dets) >= 2:
    old = gd.VIS_OBSERVE_BUDGET_MS
    stats0 = dict(gd.VIS_OBSERVE_STATS)
    gd.VIS_OBSERVE_BUDGET_MS = 1e-9
    try:
        on = nat.observe_all(dets, img_bgr=img)
    finally:
        gd.VIS_OBSERVE_BUDGET_MS = old
    check(gd.VIS_OBSERVE_STATS["truncated"] == stats0["truncated"] + 1 and gd.VIS_OBSERVE_STATS["calls"] == stats0["calls"] + 1
          and len(on) <= 1, "VIS_OBSERVE_BUDGET_MS: an expired budget keeps only the largest blob and counts it",
          "%d observations" % len(on))

# ----------------------------------------------------------- the switch --
code = ("import sys; sys.path.insert(0, %r); import params; params.override({'DET_NATIVE': %%s}, 'test'); "
        "import gate_detector as gd; "
        "d = gd.GateDetector(); print(getattr(d, 'native', False), gd.partial_lines.__module__)" % HERE)
r = subprocess.run([sys.executable, "-c", code % "True"], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.split() == ["True", "gate_native"], "DET_NATIVE=1: GateDetector and partial_lines are native",
      (r.stdout + r.stderr).strip()[-200:])
r = subprocess.run([sys.executable, "-c", code % "False"], capture_output=True, text=True)
check(r.returncode == 0 and r.stdout.split() == ["False", "gate_detector"], "DET_NATIVE=0: the Python detector, unchanged",
      (r.stdout + r.stderr).strip()[-200:])
code_flag = ("import sys; sys.path.insert(0, %r); import params; params.override({'DET_NATIVE': True, %%r: True}, 'test'); "
             "import gate_detector as gd; gd.GateDetector()" % HERE)
for flag in ("DET_HYST", "DET_SHAPEOK", "DET8", "DET_POSE8", "DET_PRIOR_CLIPCOV_DEPTH"):
    r = subprocess.run([sys.executable, "-c", code_flag % flag], capture_output=True, text=True)
    want = flag
    check(r.returncode != 0 and "NotImplementedError" in r.stderr and want in r.stderr,
          "DET_NATIVE=1 with %s=1 refuses, naming it" % flag, r.stderr.strip().splitlines()[-1][:160] if r.stderr else "")
try:
    NatDet(refine=True)
    check(False, "GateDetector(refine=True) refused natively")
except NotImplementedError:
    check(True, "GateDetector(refine=True) refused natively")

print()
if fails:
    print("FAILURES: " + ", ".join(fails))
    sys.exit(1)
print("ALL PASS")
