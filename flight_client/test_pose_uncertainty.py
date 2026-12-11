#!/usr/bin/env python3
"""pose_uncertainty: the first-order covariance against a Monte Carlo of the same fit, on Gollum's real lens. Plain script.

    python3 -s flight_client/test_pose_uncertainty.py

Each case projects the gate's corners from a known pose, adds corner noise, fits the pose from the noisy corners (the same
weighted Gauss-Newton the module uses, seeded at the truth: the 'published' pose), and asks the module for the covariance of
THAT fix. The error of the fix against the truth, in the body frame, then has a normalised squared error eᵀ Σ⁻¹ e whose mean is 3
(three dof) and whose 95 % quantile is 7.815 if the covariance is honest. The numbers are printed old/new in the message so a
regression reads as one.
"""
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import cv2                                                # noqa: E402
import pose_uncertainty as pu                             # noqa: E402

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


CAL = os.path.join(HERE, "..", "calibration", "gollum", "camera_intrinsics.json")
import json                                               # noqa: E402

_c = json.load(open(CAL))
K = np.array(_c["camera_matrix"], float)
DIST = np.array(_c["distortion_coefficients"], float).reshape(-1)
GEOM = pu.GateGeometry(2.69875 / 2.0, 1.4986 / 2.0)


def camera(tilt_deg=0.0, offset=(0.0, 0.0, 0.0)):
    return pu.CameraGeometry(K=K, dist=DIST, tilt_rad=math.radians(tilt_deg), offset_body_m=np.array(offset, float),
                             frame_scale=1.0)


def gate_pose(range_m, yaw_deg, roll_deg=0.0, az_deg=0.0, el_deg=0.0):
    """(rvec, tvec) OpenCV: the gate range_m away along (az, el), turned yaw_deg about its vertical off facing the camera."""
    az, el = math.radians(az_deg), math.radians(el_deg)
    t = range_m * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    y, rl = math.radians(yaw_deg), math.radians(roll_deg)
    Ry = np.array([[math.cos(y), 0.0, math.sin(y)], [0.0, 1.0, 0.0], [-math.sin(y), 0.0, math.cos(y)]])
    Rz = np.array([[math.cos(rl), -math.sin(rl), 0.0], [math.sin(rl), math.cos(rl), 0.0], [0.0, 0.0, 1.0]])
    # local frame (x right, y up, z toward the camera) -> OpenCV camera (x right, y down, z forward): flip y and z
    R0 = np.diag([1.0, -1.0, -1.0])
    R = Ry @ R0 @ Rz
    return cv2.Rodrigues(R)[0].reshape(3), t


def project(slots, rvec, tvec):
    obj = GEOM.obj8()[slots]
    p, _ = cv2.projectPoints(obj, rvec.reshape(3, 1), tvec.reshape(3, 1), K, DIST)
    return p.reshape(-1, 2)


def make_obs(cam, slots, rvec, tvec, img, sig, reproj=0.5):
    """The observation a detector would publish for the fit of `img` (weighted LS from the truth seed), in body-frame terms."""
    rv, tv, _, _, _ = pu.polish_pose(GEOM.obj8()[slots], img, sig, rvec, tvec, K, DIST)
    c2b = cam.cam_to_body()
    pos_body = c2b @ (pu._MOD_TO_CV.T @ tv) + cam.offset_body_m
    R = cv2.Rodrigues(rv.reshape(3, 1))[0]
    nrm = c2b @ (pu._MOD_TO_CV.T @ R[:, 2])
    uv8 = np.full((8, 2), np.nan)
    uv8[slots] = img
    return types.SimpleNamespace(uv8=uv8, corners_px=None, method="v2+pnp", range_trusted=True, normal_body_xyz=nrm,
                                 pos_body_xyz=pos_body, reproj_error_px=reproj, area_px=1e4, corner_conf8=None), \
        (pos_body, nrm)


def monte_carlo(slots, rng_m, yaw, sigma_px, n=300, tilt=0.0, offset=(0, 0, 0), roll=0.0, az=0.0, el=0.0, seed=0, **kw):
    rng = np.random.default_rng(seed)
    cam = camera(tilt, offset)
    unc = pu.PoseUncertainty(cam, GEOM, {"v2": pu.FixedCornerNoise(sigma_px)}, **kw)
    rvec, tvec = gate_pose(rng_m, yaw, roll, az, el)
    c2b = cam.cam_to_body()
    true_body = c2b @ (pu._MOD_TO_CV.T @ tvec) + cam.offset_body_m
    n_true = c2b @ (pu._MOD_TO_CV.T @ cv2.Rodrigues(rvec.reshape(3, 1))[0][:, 2])
    clean = project(slots, rvec, tvec)
    sig = np.full(len(slots), sigma_px)
    nis, ang, sr, pcs = [], [], [], []
    for _ in range(n):
        img = clean + rng.normal(size=clean.shape) * sigma_px
        o, (pb, nb) = make_obs(cam, slots, rvec, tvec, img, sig)
        pc = unc.for_observation(o)
        if pc is None or pc.reason != "ok":
            continue
        e = pb - true_body
        nis.append(float(e @ np.linalg.solve(pc.pos_cov_body, e)))
        d = nb / np.linalg.norm(nb)
        d = d if float(d @ n_true) > 0 else -d
        ang.append(math.acos(min(1.0, float(d @ n_true))))
        sr.append(pc.normal_sigma)
        pcs.append(pc)
    return np.array(nis), np.array(ang), np.array(sr), pcs


ALL8 = np.arange(8)
OUT4 = np.arange(4, 8)

# ---- 1. well conditioned: 8 corners, 10 m, 1 px: eᵀΣ⁻¹e has mean 3 and a 95 % quantile of 7.815 ----------------------
nis, ang, sn, pcs = monte_carlo(ALL8, 10.0, 20.0, 1.0)
m, cov95 = float(nis.mean()), float((nis < 7.815).mean())
chk(2.5 <= m <= 3.6 and 0.92 <= cov95 <= 0.98, "8 corners, 10 m: NIS mean 3 and 95 % coverage",
    f"mean {m:.2f} (expected 3.0, bar 2.5-3.6), coverage {cov95:.3f} (expected 0.95, bar 0.92-0.98), n {len(nis)}")
rms = float(np.sqrt(np.mean(ang ** 2) / 2.0))                  # per tangent axis
chk(0.8 <= rms / float(np.mean(sn)) <= 1.25, "8 corners, 10 m: the normal's sigma matches its Monte-Carlo spread",
    f"measured per-axis rms {math.degrees(rms):.3f} deg against the module's {math.degrees(float(np.mean(sn))):.3f} deg")

# ---- 2. the range sigma grows with range squared, the across sigma with range -------------------------------------------
_, _, _, p10 = monte_carlo(ALL8, 10.0, 20.0, 1.0, n=3)
_, _, _, p20 = monte_carlo(ALL8, 20.0, 20.0, 1.0, n=3)
ratio_r = p20[0].sigma_range_m / p10[0].sigma_range_m
ratio_a = p20[0].sigma_across_m / p10[0].sigma_across_m
chk(3.2 <= ratio_r <= 4.8, "range sigma grows as range squared (x4 for 2x range)", f"{ratio_r:.2f} (bar 3.2-4.8)")
chk(1.6 <= ratio_a <= 2.6, "across sigma grows as range (x2 for 2x range)", f"{ratio_a:.2f} (bar 1.6-2.6)")

# ---- 3. a worse corner is a worse fix ------------------------------------------------------------------------------------
_, _, _, p_half = monte_carlo(ALL8, 10.0, 20.0, 0.5, n=3)
_, _, _, p_two = monte_carlo(ALL8, 10.0, 20.0, 2.0, n=3)
chk(3.6 <= p_two[0].sigma_range_m / p_half[0].sigma_range_m <= 4.4, "range sigma is linear in the corner sigma (x4 for 0.5 -> 2 px)",
    f"{p_two[0].sigma_range_m / p_half[0].sigma_range_m:.2f}")

# ---- 4. fewer corners are a weaker fix: the outer four against all eight, and three against four -----------------------
_, _, _, p_o4 = monte_carlo(OUT4, 10.0, 20.0, 1.0, n=3)
_, _, _, p_o3 = monte_carlo(np.array([4, 5, 6]), 10.0, 20.0, 1.0, n=3)
chk(p_o4[0].sigma_range_m > p10[0].sigma_range_m * 1.05, "the outer four alone have a larger range sigma than all eight (1.13x measured)",
    f"outer 4: {p_o4[0].sigma_range_m:.3f} m, all 8: {p10[0].sigma_range_m:.3f} m")
chk(p_o3[0].sigma_range_m > p_o4[0].sigma_range_m * 1.1 and np.isfinite(p_o3[0].sigma_range_m),
    "three corners are weaker than four and still finite",
    f"3: {p_o3[0].sigma_range_m:.3f} m, 4: {p_o4[0].sigma_range_m:.3f} m")

# ---- 5. an oblique, distant four-corner fit: first order is optimistic; the number is printed, the bar is the honest one --
nis_o, _, _, _ = monte_carlo(OUT4, 24.0, 55.0, 1.0, n=400, seed=2)
mo, co = float(nis_o.mean()), float((nis_o < 7.815).mean())
chk(co >= 0.80, "oblique 55 deg, 24 m, outer four: the first-order covariance still covers most errors",
    f"mean NIS {mo:.2f} (3.0 honest), coverage {co:.3f} (0.95 honest, bar 0.80), n {len(nis_o)}")

# ---- 6. body frame: tilt and lever arm move the covariance's axes and nothing else -----------------------------------------
cam0, cam1 = camera(0.0), camera(25.0, (0.12, 0.02, 0.013))
rv, tv = gate_pose(8.0, 15.0)
img = project(ALL8, rv, tv)
sig = np.full(8, 1.0)
res = []
for cam in (cam0, cam1):
    u = pu.PoseUncertainty(cam, GEOM, {"v2": pu.FixedCornerNoise(1.0)})
    o, _ = make_obs(cam, ALL8, rv, tv, img, sig)
    res.append(u.for_observation(o))
e0, e1 = np.linalg.eigvalsh(res[0].pos_cov_body), np.linalg.eigvalsh(res[1].pos_cov_body)
chk(float(np.max(np.abs(e0 - e1) / e0)) < 1e-3, "the camera tilt rotates the position covariance and keeps its eigenvalues",
    f"max relative eigenvalue change {float(np.max(np.abs(e0 - e1) / e0)):.2e}")
chk(abs(res[0].sigma_range_m - res[1].sigma_range_m) / res[0].sigma_range_m < 1e-3, "the range sigma along the ray is the same in both mounts")
chk(float(np.max(np.abs(res[0].pos_cov_body - res[1].pos_cov_body))) > 1e-8, "the body-frame matrices differ (tilt acted)",
    f"max element difference {float(np.max(np.abs(res[0].pos_cov_body - res[1].pos_cov_body))):.2e}")

# ---- 7. a fit whose own residual exceeds its model is inflated ---------------------------------------------------------------
unc = pu.PoseUncertainty(cam0, GEOM, {"v2": pu.FixedCornerNoise(0.5)})
img_bad = img.copy()
img_bad[0] += [6.0, -5.0]
o_good, _ = make_obs(cam0, ALL8, rv, tv, img, sig)
o_bad = types.SimpleNamespace(**vars(o_good))
o_bad.uv8 = np.array(o_good.uv8)
o_bad.uv8[0] += [6.0, -5.0]
pg, pb_ = unc.for_observation(o_good), unc.for_observation(o_bad)
chk(pg.inflate < 1.2 and pb_.inflate > 3.0, "a corner 8 px off its model inflates the covariance (Birge ratio)",
    f"good fit {pg.inflate:.2f}, bad fit {pb_.inflate:.2f} (bars < 1.2 and > 3)")

# ---- 8. no corners, no covariance; an unmodelled kind, no covariance; an unknown noise model raises -------------------
o_none = types.SimpleNamespace(uv8=None, corners_px=None, method="hsv+partial", range_trusted=True,
                               normal_body_xyz=np.array([1.0, 0, 0]), pos_body_xyz=np.array([5.0, 0, 0]), reproj_error_px=0.5,
                               area_px=1e4, corner_conf8=None)
chk(unc.for_observation(o_none) is None, "a fit without corners has no corner covariance (the fusion keeps its own model)")
unc_c = pu.PoseUncertainty(cam0, GEOM, {})
chk(unc_c.for_observation(o_good) is None, "a kind with no noise model has no covariance")
try:
    pu.noise_from_dict({"model": "nonesuch"})
    chk(False, "an unknown corner noise model raises at construction")
except ValueError as e:
    chk("nonesuch" in str(e), "an unknown corner noise model raises at construction", str(e)[:60])

# ---- 9. a partial fit: the detector's range sigma plus the systematic bias, along the camera ray ------------------------------
part = pu.PoseUncertainty(cam0, GEOM, {"partial": pu.PartialNoise(across_px=1.5, bias_frac=0.10, normal_sigma_deg=8.0)})
o_part = types.SimpleNamespace(uv8=None, corners_px=None, method="hsv+partial", range_trusted=True, partial_range_sigma_m=0.30,
                               normal_body_xyz=np.array([-1.0, 0, 0]), pos_body_xyz=np.array([6.0, 0.0, 0.0]), reproj_error_px=0.5,
                               area_px=1e4, corner_conf8=None)
pp = part.for_observation(o_part)
want_r = math.hypot(0.30, 0.10 * 6.0)
chk(pp is not None and abs(pp.sigma_range_m - want_r) < 1e-9 and abs(math.sqrt(pp.pos_cov_body[0, 0]) - want_r) < 1e-6,
    "partial fit: range sigma = hypot(detector's 0.30 m, 10 % of 6 m), along the ray (body x here)",
    f"sigma_range {pp.sigma_range_m:.4f} m, cov_xx^0.5 {math.sqrt(pp.pos_cov_body[0, 0]):.4f} m, want {want_r:.4f} m")
chk(abs(math.degrees(pp.normal_sigma) - 8.0) < 1e-9, "partial fit: the normal's sigma is the model's 8 deg", f"{math.degrees(pp.normal_sigma):.3f}")
o_part.method = "v2+pnp"
chk(part.for_observation(o_part) is None, "a v2 fit with no corners is not taken for a partial fit")

# ---- 10. the net's keypoint score: a low-score corner has a larger sigma and moves the covariance --------------------------
cam_n = camera(0.0)
rv_n, tv_n = gate_pose(10.0, 20.0)
img_n = project(ALL8, rv_n, tv_n)
o_n, _ = make_obs(cam_n, ALL8, rv_n, tv_n, img_n, np.full(8, 1.0))
unc_n = pu.PoseUncertainty(cam_n, GEOM, {"net": pu.NetCornerNoise(floor_px=1.5, conf_gain_px=6.0)})
o_n.corner_conf8 = np.full(8, 0.95)
hi = unc_n.for_observation(o_n)
o_n.corner_conf8 = np.array([0.95] * 7 + [0.2])
lo = unc_n.for_observation(o_n)
chk(lo.sigma_range_m > hi.sigma_range_m * 1.02 and lo.sigma_across_m > hi.sigma_across_m,
    "net: one corner at score 0.2 against 0.95 raises the pose sigma", f"range {hi.sigma_range_m:.4f} -> {lo.sigma_range_m:.4f} m, "
    f"across {hi.sigma_across_m:.4f} -> {lo.sigma_across_m:.4f} m")
o_n.corner_conf8 = None
o_n.method = "v2+net"                          # no scores: the method alone says it is the net's
chk(unc_n.for_observation(o_n).reason == "ok" and np.isfinite(unc_n.for_observation(o_n).sigma_range_m),
    "net: a fit with no scores uses the model's `conf_missing` and still has a covariance")

# ---- 11. the hooks for other estimators --------------------------------------------------------------------------------------
Cx = np.diag([0.04, 0.01, 0.01])
o_ext = types.SimpleNamespace(**vars(o_good))
o_ext.external_pose_cov = (Cx, 0.03)
pe = unc.for_observation(o_ext)
chk(pe.reason == "external" and np.array_equal(pe.pos_cov_body, Cx) and pe.normal_sigma == 0.03,
    "external pose covariance (the rigid gate-9 model): passed through unchanged", f"reason {pe.reason}")
o_sc = types.SimpleNamespace(**vars(o_good))
o_sc.corner_sigma_scale8 = np.array([1, 1, 1, 1, 8.0, 1, 1, 1])
p_all, p_amodal = unc.for_observation(o_good), unc.for_observation(o_sc)
chk(p_amodal.sigma_range_m > p_all.sigma_range_m * 1.0005 and p_amodal.n_pts == 8,
    "per-corner sigma scale: one amodal corner at x8 raises the pose sigma", f"{p_all.sigma_range_m:.5f} -> {p_amodal.sigma_range_m:.5f} m")
o_sc.corner_sigma_scale8 = np.array([1, 1, 1, 1, np.inf, 1, 1, 1])
p_drop = unc.for_observation(o_sc)
chk(p_drop.n_pts == 7 and p_drop.sigma_range_m > p_all.sigma_range_m, "per-corner sigma scale: inf drops the corner (7 used)",
    f"n_pts {p_drop.n_pts}, {p_all.sigma_range_m:.5f} -> {p_drop.sigma_range_m:.5f} m")

# ---- 12. a fit of the opening's four corners alone gets the `inner_only_scale` widening, a fit with the outer corners does not ----------
INN4 = np.arange(0, 4)
cm_ = pu.PoseUncertainty(cam0, GEOM, {"classical": pu.ClassicalCornerNoise(floor_px=1.0, inner_only_scale=5.0)})
cm1 = pu.PoseUncertainty(cam0, GEOM, {"classical": pu.ClassicalCornerNoise(floor_px=1.0)})
img_i = project(INN4, rv, tv)
o_i, _ = make_obs(cam0, INN4, rv, tv, img_i, np.ones(4))
o_i.method = "hsv+inner-solvepnp"
w5, w1 = cm_.for_observation(o_i), cm1.for_observation(o_i)
chk(4.9 <= w5.sigma_range_m / w1.sigma_range_m <= 5.1, "inner-only scale: the opening's four corners alone read 5x the range sigma (bar 4.9-5.1; the weak prior makes 4.98)",
    f"{w1.sigma_range_m:.4f} -> {w5.sigma_range_m:.4f} m (x{w5.sigma_range_m / w1.sigma_range_m:.2f})")
o_8, _ = make_obs(cam0, ALL8, rv, tv, project(ALL8, rv, tv), np.ones(8))
o_8.method = "hsv+edges+solvepnp"
chk(abs(cm_.for_observation(o_8).sigma_range_m / cm1.for_observation(o_8).sigma_range_m - 1.0) < 1e-9,
    "inner-only scale: a fit that has the outer corners is untouched")

print("\n%d failure(s)" % len(fails))
sys.exit(1 if fails else 0)
