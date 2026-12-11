#!/usr/bin/env python3
"""The C++ pose-covariance annotator (native/detector_v2/pose_cov.cpp, `_gate_v2_native.PoseCov`) against its Python reference
(flight_client/pose_uncertainty.py), on the 0185 sightings and on synthetic cases the flight has none of.

    python3 flight_client/test_pose_cov_native.py            # Linux / WSL with native/build.sh detector_v2

The same observation goes through both: the corners (v2's eight, a classical four, the opening's four alone, a partial fit with only the
detector's range sigma), the method, the reprojection error, the published pose. Compared per fix: whether there is a covariance at
all, the 3 x 3 body-frame matrix (largest element difference over the largest element), the normal's sigma, the range sigma.

What it is held to: the linear algebra differs (numpy's LAPACK against a plain elimination in the C++), so this is a tolerance on a
converged fit, not bit for bit; the tolerance is stated below and the measured worst case is in every label.
"""
import json
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import pose_uncertainty as pu                 # noqa: E402

try:
    import _gate_v2_native as v2n             # noqa: E402
    HAVE = hasattr(v2n, "PoseCov")
except ImportError:
    HAVE = False

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


if not HAVE:
    print("SKIP the C++ annotator is not built here (native/build.sh detector_v2)")
    sys.exit(0)

REL_TOL = 1e-9          # the bar: relative to the largest element, on the 0185 sightings
CAL = os.path.join(REPO, "calibration", "gollum", "camera_intrinsics.json")
NOISE = os.path.join(HERE, "corner_noise_pq2.json")
DATA = os.path.join(HERE, "sightings_0185_published.parquet")     # was diagnostics/2026-10-16_pose_uncertainty_in_fusion/data/


def python_vs_cpp(unc, cpp, obs, tag):
    """(worst relative cov difference, worst relative normal sigma difference, mismatches in 'has a covariance', n compared)."""
    worst_c = worst_n = 0.0
    mism = n = 0
    for o in obs:
        pc = unc.for_observation(types.SimpleNamespace(**o["py"]))
        cc = cpp.annotate(o["cpp"])
        py_ok = pc is not None and pc.reason == "ok" and bool(np.all(np.isfinite(pc.pos_cov_body)))
        if py_ok != (cc is not None):
            mism += 1
            continue
        if not py_ok:
            continue
        n += 1
        scale = float(np.max(np.abs(pc.pos_cov_body)))
        worst_c = max(worst_c, float(np.max(np.abs(np.asarray(cc["cov"]) - pc.pos_cov_body))) / scale)
        worst_n = max(worst_n, abs(cc["normal_sigma"] - pc.normal_sigma) / max(pc.normal_sigma, 1e-12))
    return worst_c, worst_n, mism, n


def obs_pair(method, uv8=None, c4=None, pos=(8.0, 0.5, -0.3), normal=(-1.0, 0.1, 0.0), reproj=0.5, area=2e4, psig=None, conf8=None,
             trusted=True):
    py = dict(uv8=uv8, corners_px=c4, method=method, range_trusted=trusted, normal_body_xyz=np.array(normal, float),
              pos_body_xyz=np.array(pos, float), reproj_error_px=reproj, area_px=area, corner_conf8=conf8,
              partial_range_sigma_m=psig)
    cpp = dict(uv8=uv8, corners_px=c4, method=method, range_trusted=trusted, normal=np.array(normal, float), pos=np.array(pos, float),
               reproj_px=reproj, area_px=area, partial_range_sigma_m=psig, conf8=conf8)
    return dict(py=py, cpp=cpp)


# ---- 1. the 0185 sightings: every published ranged fix of the V1pV2 sweep -------------------------------------------------------
# to_tap and camera_from are tools/pose_unc/pose_vs_labels.py's (the study is at the tag archive/pq2-full-research)
SCALE = 0.5                                   # the 960 tap / the 1920 calibration


def to_tap(u):
    """The inverse of v1pv2_frames.to_1920 (u1920 = 2 u960 + 0.5)."""
    return (np.asarray(u, float) - 0.5) / 2.0


def camera_from(calib_path):
    c = json.load(open(calib_path))
    K = np.array(c["camera_matrix"], float).copy()
    K[0, :] *= SCALE
    K[1, :] *= SCALE
    K[2, 2] = 1.0
    off = np.array(c.get("camera_offset_body_m", [0.0, 0.0, 0.0]), float)
    return pu.CameraGeometry(K=K, dist=np.array(c["distortion_coefficients"], float).reshape(-1),
                             tilt_rad=math.radians(float(c.get("camera_tilt_deg", 0.0))), offset_body_m=off, frame_scale=SCALE)


cam = camera_from(CAL)
geom = pu.GateGeometry(2.69875 / 2.0, 1.4986 / 2.0)
unc = pu.PoseUncertainty(cam, geom, pu.load_noise_file(NOISE))
cpp = v2n.PoseCov(pu.native_config(unc))

if os.path.exists(DATA):
    import pandas as pd
    sw = pd.read_parquet(DATA)
    rows = []
    for r in sw.itertuples(index=False):
        uv8 = to_tap(np.array(r.uv8, float).reshape(8, 2))
        c4 = np.array(r.corners4, float).reshape(4, 2)
        rows.append(obs_pair(str(r.method), uv8=uv8 if np.any(np.isfinite(uv8)) else None,
                             c4=to_tap(c4) if np.all(np.isfinite(c4)) else None,
                             pos=(r.px, r.py, r.pz), normal=(r.nx, r.ny, r.nz), reproj=float(r.reproj_px), area=float(r.area_px),
                             psig=float(r.partial_range_sigma_m) if r.partial_range_sigma_m == r.partial_range_sigma_m else None))
    by = {}
    for r, o in zip(sw.itertuples(index=False), rows):
        by.setdefault(str(r.method), []).append(o)
    wc, wn, mism, n = python_vs_cpp(unc, cpp, rows, "0185")
    chk(mism == 0 and n > 5000, "0185: both sides give a covariance for the same fixes, none for the same others",
        f"{n} fixes with one, {mism} disagree, of {len(rows)}")
    chk(wc <= REL_TOL, "0185: the 3 x 3 body-frame covariance agrees with the Python (bar %.0e of the largest element)" % REL_TOL,
        f"worst {wc:.2e} over {n} fixes")
    chk(wn <= REL_TOL, "0185: the normal's sigma agrees with the Python (bar %.0e relative)" % REL_TOL, f"worst {wn:.2e}")
    for m, lst in sorted(by.items()):
        c, nn, mi, k = python_vs_cpp(unc, cpp, lst, m)
        chk(mi == 0 and c <= REL_TOL and nn <= REL_TOL, "0185 %s: %d fixes" % (m, len(lst)), f"cov {c:.2e}, normal {nn:.2e}, disagreeing {mi}")
else:
    print("SKIP the 0185 sightings (%s not found)" % DATA)

# ---- 2. synthetic cases: the shapes 0185 has none of (a net fit with scores, a common-mode term, a tilted mount, the lever arm) -----
import cv2                                    # noqa: E402

K = np.array(json.load(open(CAL))["camera_matrix"], float)
DIST = np.array(json.load(open(CAL))["distortion_coefficients"], float).reshape(-1)
rng = np.random.default_rng(3)


def synth(cam2, noise, n_obs, kinds):
    unc2 = pu.PoseUncertainty(cam2, geom, noise)
    cpp2 = v2n.PoseCov(pu.native_config(unc2))
    c2b = cam2.cam_to_body()
    out = []
    for i in range(n_obs):
        r = rng.uniform(4.0, 16.0)
        az, el, yaw = rng.uniform(-0.4, 0.4), rng.uniform(-0.15, 0.15), rng.uniform(-0.8, 0.8)
        t = r * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
        Ry = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
        R = Ry @ np.diag([1.0, -1.0, -1.0])
        rv = cv2.Rodrigues(R)[0].reshape(3)
        kind = kinds[i % len(kinds)]
        slots = {"v2": np.arange(8), "outer": np.arange(4, 8), "inner": np.arange(0, 4), "net": np.arange(8)}[kind]
        obj = geom.obj8()[slots]
        img = cv2.projectPoints(obj, rv.reshape(3, 1), t.reshape(3, 1), cam2.K, cam2.dist)[0].reshape(-1, 2) \
            + rng.normal(size=(len(slots), 2)) * 1.2
        uv8 = np.full((8, 2), np.nan)
        uv8[slots] = img
        pos_body = c2b @ (pu._MOD_TO_CV.T @ (t + rng.normal(size=3) * 0.05)) + cam2.offset_body_m
        nrm_body = c2b @ (pu._MOD_TO_CV.T @ R[:, 2])
        conf = np.clip(rng.uniform(0.15, 1.0, 8), 0, 1) if kind == "net" else None
        if kind == "outer":
            o = obs_pair("hsv+edges+solvepnp", c4=img, pos=pos_body, normal=nrm_body, reproj=rng.uniform(0.3, 2.0))
        elif kind == "inner":
            o = obs_pair("hsv+inner-solvepnp", c4=img, pos=pos_body, normal=nrm_body, reproj=rng.uniform(0.3, 2.0))
        elif kind == "net":
            o = obs_pair("v2+net", uv8=uv8, pos=pos_body, normal=nrm_body, reproj=rng.uniform(0.3, 3.0), conf8=conf)
        else:
            o = obs_pair("v2+pnp+trusted+outer", uv8=uv8, pos=pos_body, normal=nrm_body, reproj=rng.uniform(0.3, 2.0))
        out.append(o)
    # partial fits, with and without the detector's sigma
    for r_ in (5.0, 9.0):
        out.append(obs_pair("hsv+partial", pos=(r_, 0.4, -0.2), normal=(-1.0, 0.0, 0.0), psig=0.3))
    out.append(obs_pair("hsv+partial", pos=(7.0, 0.0, 0.0), normal=(-1.0, 0.0, 0.0), psig=None))
    return unc2, cpp2, out


noise_all = {"classical": pu.ClassicalCornerNoise(floor_px=0.7, size_frac=0.002, resid_gain=0.9, inner_only_scale=4.0, common_mode_px=0.0),
             "v2": pu.ClassicalCornerNoise(floor_px=0.5, resid_gain=0.8),
             "net": pu.NetCornerNoise(floor_px=0.6, conf_gain_px=3.0, resid_gain=1.4),
             "partial": pu.PartialNoise(across_px=1.5, bias_frac=0.15, normal_sigma_deg=8.0)}
cams = [pu.CameraGeometry(K=K, dist=DIST, tilt_rad=0.0, offset_body_m=np.zeros(3), frame_scale=1.0),
        pu.CameraGeometry(K=K * np.array([[0.5], [0.5], [1.0]]), dist=DIST, tilt_rad=math.radians(-7.5),
                          offset_body_m=np.array([0.12, 0.02, 0.013]), frame_scale=0.5)]
for ci, c_ in enumerate(cams):
    unc2, cpp2, obs = synth(c_, noise_all, 120, ["v2", "outer", "inner", "net"])
    wc, wn, mism, n = python_vs_cpp(unc2, cpp2, obs, "synth")
    chk(mism == 0 and wc <= 1e-8 and wn <= 1e-8, "synthetic, camera %d (v2, outer, inner-only, net with scores, partial)" % ci,
        f"{n} fixes, cov {wc:.2e}, normal {wn:.2e}, disagreeing {mism}")

# the common-mode term goes through the general (non-diagonal) information
noise_cm = dict(noise_all, classical=pu.ClassicalCornerNoise(floor_px=0.7, resid_gain=0.9, common_mode_px=0.6),
                v2=pu.ClassicalCornerNoise(floor_px=0.5, resid_gain=0.8, common_mode_px=0.6))
unc3, cpp3, obs = synth(cams[1], noise_cm, 60, ["v2", "outer"])
wc, wn, mism, n = python_vs_cpp(unc3, cpp3, obs, "cm")
chk(mism == 0 and wc <= 1e-8 and wn <= 1e-8, "synthetic with a common-mode corner term (the general 2n x 2n information)",
    f"{n} fixes, cov {wc:.2e}, normal {wn:.2e}")

# ---- 2b. bearing-only rows (BearingNoise): a centroid / nf-pair / corners+mixed row has the across-ray sigma, a PnP-length bearing none
brg = []
for m_, p_ in (("hsv+centroid", (2.0, 0.3, -0.1)), ("hsv+nf-pair", (7.8, -1.2, 0.4)), ("v2+corners+mixed", (3.2, 0.1, 0.0)), ("hsv+bbox-only", (12.0, 2.0, -1.0))):
    brg.append(obs_pair(m_, pos=p_, normal=None, trusted=False))
wc, wn, mism, n = python_vs_cpp(unc, cpp, brg, "bearing")
chk(mism == 0 and n == 4 and wc <= 1e-12, "bearing-only rows without a PnP range: the across-ray sigma, both sides", f"{n} rows, cov {wc:.2e}, disagreeing {mism}")
for m_ in ("hsv+solvepnp", "v2+pnp+trusted+outer"):
    o_ = obs_pair(m_, pos=(5.0, 0.0, 0.0), normal=None, trusted=False)
    chk(unc.for_observation(types.SimpleNamespace(**o_["py"])) is None and cpp.annotate(o_["cpp"]) is None,
        "a bearing that carries a PnP length (%s) keeps the fixed model on both sides" % m_)
c_ = cpp.annotate(brg[0]["cpp"])["cov"]
u_ = np.array([2.0 - 0.12, 0.3 - 0.02, -0.1 - 0.013]); u_ /= np.linalg.norm(u_)
lat_ = float(np.sqrt(u_ @ u_ * 0 + np.trace(c_) - u_ @ c_ @ u_) / np.sqrt(2.0))
chk(abs(lat_ - math.hypot(1.05, 0.06 * np.linalg.norm([2.0 - 0.12, 0.3 - 0.02, -0.1 - 0.013]))) < 1e-9 * 10 and abs(float(u_ @ c_ @ u_) - 2500.0) < 1e-6,
    "the centroid row's covariance is 1.05 m across the ray (+6 % of range in quadrature) and 50 m along it", f"across {lat_:.4f} m, along {float(np.sqrt(u_ @ c_ @ u_)):.2f} m")

# ---- 3. refusals the same on both sides ---------------------------------------------------------------------------------------------
bad = obs_pair("v2+pnp+trusted+outer", uv8=np.full((8, 2), np.nan), pos=(8, 0, 0))
bad["py"]["range_trusted"] = False
bad["cpp"]["range_trusted"] = False
chk(unc.for_observation(types.SimpleNamespace(**bad["py"])) is None and cpp.annotate(bad["cpp"]) is None,
    "a bearing-only sighting has no covariance on either side")
try:
    pu.native_config(pu.PoseUncertainty(cam, geom, {"classical": pu.FixedCornerNoise(1.0)}))
    chk(False, "the fixed noise model has no C++ twin and says so at construction")
except ValueError as e:
    chk("no C++ twin" in str(e), "the fixed noise model has no C++ twin and says so at construction", str(e)[:70])

print("\n%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)
