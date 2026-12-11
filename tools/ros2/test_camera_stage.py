"""The camera stage (native/sim_camera, tools/ros2/camera_stage.py) against what it must produce:
the static lens map with no motion, the closed-form inverse of a rotation and of a plane's
parallax under the rolling shutter, an occluder's edges where the row-time projection puts them
with its disocclusion filled by the far surface, the exposure's sampling, and the sensor equal to
sensor_sim.py's on the deterministic part.

    python3 -s -m pytest -q tools/ros2/test_camera_stage.py      (WSL; needs native/build.sh sim_camera)
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import camera_stage as cs  # noqa: E402
import sim_camera as sc  # noqa: E402

N = pytest.importorskip("_sim_camera_native")

CAM = sc.Camera.for_drone("gollum")
STAGE = cs.CameraStage(CAM)
W, H, F, CX, CY, _ = STAGE.render
R_MS = 9.8


def rays():
    j, i = np.mgrid[0:H, 0:W].astype(float)
    return (i - CX) / F, (j - CY) / F


def scene_planes(near=None, far_z=30.0, tilt=None):
    """(render BGR, depth): a far plane (Z = far_z, a smooth blue-green texture) and optionally a
    near fronto-parallel rectangle (Z, half widths a, b: red). `tilt` (n, d): the far surface is the
    plane n . X = d instead."""
    x, y = rays()
    if tilt is not None:
        n, d = tilt
        Z = d / (n[0] * x + n[1] * y + n[2])
    else:
        Z = np.full_like(x, far_z)
    X, Y = Z * x, Z * y
    img = np.zeros((H, W, 3), np.uint8)
    img[..., 0] = (128 + 100 * np.sin(X * 3.1) * np.cos(Y * 2.3)).astype(np.uint8)
    img[..., 1] = (100 + 80 * np.cos(X * 1.7 + Y * 0.9)).astype(np.uint8)
    img[..., 2] = 30
    if near is not None:
        zn, a, b, cx0, cy0 = near
        inside = (np.abs(zn * x - cx0) <= a) & (np.abs(zn * y - cy0) <= b) & (zn < Z)
        Z = np.where(inside, zn, Z)
        img[inside] = (0, 0, 255)
    return img, Z.astype(np.float32)


def out_rays():
    """The output pixels' undistorted rays (the static map's, through the pinhole)."""
    return (STAGE.map_x.astype(float) - CX) / F, (STAGE.map_y.astype(float) - CY) / F


def rodrigues(w, t):
    th = float(np.linalg.norm(w)) * t
    if abs(th) < 1e-18:
        return np.eye(3)
    k = np.asarray(w, float) / np.linalg.norm(w)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def row_tau(v_rows, readout_s, Hout=CAM.height):
    return ((v_rows + 0.5) / Hout - 0.5) * readout_s


def analytic_plane_map(omega, vel, n, d, readout_s):
    """The exact source of every output pixel for the plane n . X = d (render camera): its ray at the
    row's time tau, P0 = R(omega tau) lam r + v tau with n . P0 = d, projected into the pinhole."""
    xr, yr = out_rays()
    v_rows = np.arange(CAM.height, dtype=float)[:, None] * np.ones((1, CAM.width))
    tau = row_tau(v_rows, readout_s)
    mx = np.empty_like(xr)
    my = np.empty_like(yr)
    n = np.asarray(n, float)
    vel = np.asarray(vel, float)
    for r in range(CAM.height):           # one tau a row: one rotation a row
        Rm = rodrigues(omega, tau[r, 0])
        rr = np.stack([xr[r], yr[r], np.ones(CAM.width)], 0)
        Rr = Rm @ rr
        lam = (d - n @ vel * tau[r, 0]) / (n @ Rr)
        P = lam * Rr + (vel * tau[r, 0])[:, None]
        mx[r] = F * P[0] / P[2] + CX
        my[r] = F * P[1] / P[2] + CY
    return mx, my


def interior(m=4):
    sl = np.zeros((CAM.height, CAM.width), bool)
    sl[m:-m, m:-m] = True
    return sl


# --------------------------------------------------------------------------------- the lens ---

def test_no_motion_is_the_static_lens_map_through_the_raster():
    img, Z = scene_planes(near=(3.0, 0.8, 0.6, 0.2, -0.1))
    mx, my, st, _kind = STAGE.source_map(Z, [0, 0, 0], [0, 0, 0], cs.shutter(force_raster=True))
    err = np.hypot(mx - STAGE.map_x, my - STAGE.map_y)
    # the triangles interpolate the inverse of the forward lens: rounding only
    assert float(np.nanmax(err)) < 2e-3, float(np.nanmax(err))
    assert st["holes"] == 0, st
    assert st["stretched"] > 1000, st          # the rectangle's antialiased rim, drawn behind (edge triangles)


def test_no_motion_without_raster_is_the_map_exactly():
    _img, Z = scene_planes()
    mx, my, _st, _kind = STAGE.source_map(Z, [0, 0, 0], [0, 0, 0], cs.shutter())
    assert np.array_equal(mx, STAGE.map_x) and np.array_equal(my, STAGE.map_y)


# ----------------------------------------------------------------------- the rolling shutter ---

def test_rotation_at_800_dps_matches_the_closed_form():
    omega = [0.5, -3.0, 14.0]               # 14 rad/s about the optical axis = 802 deg/s, plus pitch and yaw
    _img, Z = scene_planes(far_z=10.0)
    mx, my, st, _kind = STAGE.source_map(Z, omega, [0, 0, 0], cs.shutter())
    ax, ay = analytic_plane_map(omega, [0, 0, 0], [0, 0, 1], 10.0, R_MS * 1e-3)
    err = np.hypot(mx - ax, my - ay)[interior()]
    assert float(np.max(err)) < 0.01, float(np.max(err))
    # and the shutter is not a no-op: the top and bottom rows moved by tens of pixels
    shift = np.hypot(mx - STAGE.map_x, my - STAGE.map_y)
    assert 60 < float(np.max(shift)) < 120, float(np.max(shift))
    assert st["holes"] == 0 and st["unrecorded"] == 0, st


def test_plane_parallax_at_15_6_mps_matches_the_closed_form():
    omega, vel = [0.3, 2.0, -1.0], [3.0, -2.0, 15.0]       # |v| 15.6 m/s (Alex's top speed)
    n = np.array([0.2, 0.1, 1.0])
    n /= np.linalg.norm(n)
    d = 4.0
    _img, Z = scene_planes(tilt=(n, d))
    mx, my, st, _kind = STAGE.source_map(Z, omega, vel, cs.shutter())
    ax, ay = analytic_plane_map(omega, vel, n, d, R_MS * 1e-3)
    err = np.hypot(mx - ax, my - ay)[interior()]
    assert float(np.max(err)) < 0.01, float(np.max(err))


def test_readout_sign_and_middle_row():
    """Rows below the middle are later: a pan to the right (omega_y > 0 in OpenCV: x turns toward
    z...) moves the bottom row's source the opposite way from the top row's, and the middle rows
    are the render's (tau = 0 at v = 539.5)."""
    _img, Z = scene_planes(far_z=50.0)
    mx, _my, _st, _kind = STAGE.source_map(Z, [0.0, 5.0, 0.0], [0, 0, 0], cs.shutter())
    du = mx - STAGE.map_x
    top, mid, bot = float(np.median(du[2])), float(np.median(du[539:541])), float(np.median(du[-3]))
    assert abs(mid) < 0.02, mid
    assert top * bot < 0 and abs(abs(top) - abs(bot)) < 0.05 * abs(top), (top, bot)
    # 5 rad/s over row 2's time (-4.877 ms) at the principal column: f x 5 x 4.877 ms = 30.9 px,
    # and its SIGN: row 2 is exposed before the render's instant, when the camera (panning right)
    # still pointed left, so it shows what the render has to the LEFT -- its source column is the
    # smaller one (du < 0; the last rows, exposed after, du > 0). The magnitudes above are symmetric
    # and pass with the readout reversed (top row last); this does not (checked 2026-10-14).
    c = int(round(CAM.K[0, 2]))
    assert -31.4 < float(du[2, c]) < -30.4, f"row 2's source shift {float(du[2, c]):+.2f} px, expected -30.9 (top row first)"
    assert 30.4 < float(du[-3, c]) < 31.4, f"row 1077's source shift {float(du[-3, c]):+.2f} px, expected +30.9"


def test_forward_points_solve_the_row_fixed_point():
    omega, vel = [1.0, -8.0, 12.0], [4.0, 1.0, 14.0]
    pts = np.array([[900.0, 600.0], [1500.0, 900.0], [W / 2, H - 450.0]])
    z = np.array([3.0, 5.0, 4.0])
    out = STAGE.forward_points(pts, z, omega, vel, cs.shutter())
    for (u0, v0), zz, (u, v, _z) in zip(pts, z, out):
        P = np.array([(u0 - CX) / F * zz, (v0 - CY) / F * zz, zz])
        tau = row_tau(v, R_MS * 1e-3)
        Q = rodrigues(omega, -tau) @ (P - np.asarray(vel) * tau)
        xd = CAM.distort_norm(np.array([Q[0] / Q[2], Q[1] / Q[2]]))
        uu, vv = xd[0] * CAM.K[0, 0] + CAM.K[0, 2], xd[1] * CAM.K[1, 1] + CAM.K[1, 2]
        assert abs(uu - u) < 1e-4 and abs(vv - v) < 1e-4, (uu, u, vv, v)


def test_occluder_edges_and_its_disocclusion():
    """A red rectangle 3 m out in front of a plane 30 m out, the camera moving 15 m/s sideways: the
    rectangle's pixels in the output are exactly those whose own row-time ray hits it, and the
    background it uncovers is the far plane's (no red), as many pixels as the parallax opens."""
    zn, a, b = 3.0, 0.6, 0.45
    img, Z = scene_planes(near=(zn, a, b, 0.0, 0.0))
    vel = [15.0, 0.0, 0.0]
    lin, st = STAGE.expose(img, Z, [0, 0, 0], vel, cs.shutter(exposure_ms=0.0))
    out = N.to_uint8(lin, 1.2411892385014884, 0.0153126705853613)
    red = (out[..., 2] > 200) & (out[..., 0] < 60) & (out[..., 1] < 60)
    xr, yr = out_rays()
    tau = row_tau(np.arange(CAM.height, dtype=float), R_MS * 1e-3)[:, None]
    X0 = zn * xr + vel[0] * tau             # the ray at its row time meets z = zn there (no rotation)
    want = (np.abs(X0) <= a) & (np.abs(zn * yr) <= b)
    mism = red ^ want
    per = 2 * (want.any(0).sum() + want.any(1).sum())          # the rectangle's perimeter in pixels
    assert mism.sum() < 1.0 * per, (int(mism.sum()), int(per))
    iou = (red & want).sum() / max((red | want).sum(), 1)
    assert iou > 0.99, iou
    # the disocclusion: output pixels whose true surface at their row time is the far plane at a point
    # the rectangle hides in the render (its direction from the render's camera falls on the rectangle)
    P0x, P0y = 30.0 * xr + vel[0] * tau, 30.0 * yr
    hidden = (np.abs(zn * P0x / 30.0) <= a) & (np.abs(zn * P0y / 30.0) <= b)
    D = ~want & hidden
    width_px = int(want.any(0).sum())
    # every such pixel is a hole; the other holes are the rows along the top and bottom edges, where a
    # quad joins the rectangle's row to the plane's with a sideways offset (both edges: <= 2 rows)
    _mx, _my, _s, kind = STAGE.source_map(Z, [0, 0, 0], vel, cs.shutter(exposure_ms=0.0))
    hole = kind >= 2
    assert int(hole.sum()) == st["holes"], (int(hole.sum()), st["holes"])
    from scipy.ndimage import binary_dilation
    assert int((D & ~hole).sum()) < 0.03 * int(D.sum()), (int((D & ~hole).sum()), int(D.sum()))
    rows = np.where(want.any(1))[0]
    extra = hole & ~binary_dilation(D, iterations=1)
    ey = np.where(extra)[0]
    off_edge = ~((np.abs(ey - rows.min()) <= 2) | (np.abs(ey - rows.max()) <= 2))
    # a few pixels where the side strip is just over the 2 px an edge triangle may stretch
    assert int(off_edge.sum()) <= 0.005 * int(D.sum()), (int(off_edge.sum()), np.unique(ey[off_edge])[:20])
    assert int(D.sum()) > 1500, int(D.sum())
    # filled from the far side, never the occluder (past the 1-px boundary, where the edge triangles blend)
    assert int((red & D & ~binary_dilation(want, iterations=1)).sum()) == 0, int((red & D).sum())
    # and nothing red outside the rectangle by more than a pixel
    from scipy.ndimage import binary_dilation
    assert int((red & ~binary_dilation(want, iterations=1)).sum()) == 0


# -------------------------------------------------------------------------------- exposure ---

def test_exposure_instants_follow_the_travel():
    _img, Z = scene_planes(far_z=20.0)
    t, L = STAGE.native.instants(Z, [0.0, 14.0, 0.0], [0, 0, 0], cs.shutter(readout_ms=0.0, exposure_ms=1.0))
    # the same travel by sim_camera's own lens (Python): the output's pixels' rays turned by -/+7 mrad
    gu, gv = np.meshgrid(np.linspace(0, CAM.width - 1, 64), np.linspace(0, CAM.height - 1, 36))
    xy = CAM.undistort_norm(np.stack([(gu.ravel() - CAM.K[0, 2]) / CAM.K[0, 0], (gv.ravel() - CAM.K[1, 2]) / CAM.K[1, 1]], -1))
    P = np.concatenate([xy, np.ones((len(xy), 1))], 1)
    ends = []
    for tau in (-0.5e-3, 0.5e-3):
        Q = P @ rodrigues([0.0, 14.0, 0.0], -tau).T
        d = CAM.distort_norm(Q[:, :2] / Q[:, 2:3])
        ends.append(np.stack([d[:, 0] * CAM.K[0, 0], d[:, 1] * CAM.K[1, 1]], -1))
    want_L = float(np.max(np.linalg.norm(ends[1] - ends[0], axis=1)))
    assert abs(L / want_L - 1) < 0.03 and 30 < want_L < 40, (L, want_L)
    assert len(t) == min(64, math.ceil(L / 0.5) + 1) and abs(t[0] + 0.5e-3) < 1e-12 and abs(t[-1] - 0.5e-3) < 1e-12, (len(t), L)
    t2, L2 = STAGE.native.instants(Z, [0.0, 1.0, 0.0], [0, 0, 0], cs.shutter(exposure_ms=0.1))
    assert t2 == [0.0] and L2 < 0.5, (t2, L2)


# ---------------------------------------------------------------------------------- sensor ---

def test_sensor_equals_sensor_sim_without_the_noise():
    import sensor_sim as ss
    rng = np.random.default_rng(4)
    base = rng.integers(0, 256, (90, 120, 3)).astype(np.uint8)
    import cv2
    img = cv2.resize(base, (480, 360), interpolation=cv2.INTER_CUBIC)
    lin = ss.to_linear(img).astype(np.float32)
    ref = ss.Sensor(psf_sigma=1.81640625, a=0.0, chroma_sigma=6.0).apply_linear(lin)
    d = cs.sensor_dict(noise=False, yuv420=False)
    got = N.apply_sensor(lin, {k: v for k, v in d.items() if k != "source"}, 0, 4)
    assert d["psf_sigma"] == pytest.approx(1.81640625) and d["chroma_sigma"] == 6.0, d
    diff = np.abs(got.astype(int) - ref.astype(int))
    assert int(diff.max()) == 0, (int(diff.max()), int((diff > 0).sum()))


def test_sensor_noise_variance_is_a_times_level():
    import sensor_sim as ss
    lin = np.full((600, 800, 3), 100.0, np.float32)
    s = dict(a=0.5, b=0.0, psf_sigma=0.0, chroma_sigma=0.0, yuv420=False, seed=7)
    out = N.apply_sensor(lin, s, 3, 4)
    var = float(np.var(ss.to_linear(out)))
    assert abs(var / (0.5 * 100.0) - 1) < 0.06, var
    again = N.apply_sensor(lin, s, 3, 1)               # one thread, the same noise
    assert np.array_equal(out, again)
    other = N.apply_sensor(lin, s, 4, 4)               # another frame, other noise
    assert not np.array_equal(out, other)


def test_gauss_noise_is_unit_and_thread_free():
    a = N.gauss_noise(500, 700, 11, 2, 0, 1)
    b = N.gauss_noise(500, 700, 11, 2, 0, 8)
    assert np.array_equal(a, b)
    assert abs(float(a.mean())) < 0.01 and abs(float(a.var()) - 1) < 0.01, (a.mean(), a.var())


def test_yuv420_halves_the_chroma_resolution():
    """apply_sensor's 4:2:0 (chroma_420): red right of an ODD column edge (21), black left. Luma keeps
    the edge; the red spreads over the half-red block (20, 21) and a pixel past it, ramping."""
    img = np.zeros((40, 40, 3), np.float32)
    img[:, 21:] = (3.9, 3.9, 255.0)
    out = N.apply_sensor(img, dict(yuv420=True), 0, 1)
    r = out[20, 18:24, 2].astype(int)
    # measured 2026-10-14: 0 22 67 187 232 254 -- monotone, the edge's two columns in between
    assert r[0] < 5 and r[-1] > 245 and all(np.diff(r) > 0), r
    assert 10 < r[1] < 40 and 40 < r[2] < 120 and 150 < r[3] < 220, r
    plain = N.apply_sensor(img, dict(yuv420=False), 0, 1)
    assert int(plain[20, 20, 2]) < 5 and int(plain[20, 21, 2]) == 255, plain[20, 18:24, 2]


def test_frame_end_to_end_shape_and_tap():
    img, Z = scene_planes(near=(5.0, 1.0, 1.0, 0.0, 0.0))
    # the old 0.1 ms exposure: under step_px of travel, one instant
    out, tap, st = STAGE.frame(img, Z, [0.1, 0.2, 0.3], [1.0, 0.0, 0.5], cs.shutter(exposure_ms=cs.EXPOSURE_MS_OLD),
                               cs.sensor_dict(seed=1), frame=5)
    assert out.shape == (1080, 1920, 3) and tap.shape == (540, 960, 3), (out.shape, tap.shape)
    assert st["n_sub"] == 1 and st["max_row_iters"] >= 2, st
    # the flown pin, 2 ms (the default 2026-10-18 to 2026-12-06): 20x the travel, ceil(L / 0.5) + 1 instants
    # (measured 2026-10-18: L 1.39 px -> 4 instants)
    _o, _t, st2 = STAGE.frame(img, Z, [0.1, 0.2, 0.3], [1.0, 0.0, 0.5], cs.shutter(exposure_ms=cs.FLOWN_EXPOSURE_MS),
                              cs.sensor_dict(seed=1), frame=5)
    assert cs.FLOWN_EXPOSURE_MS == 2.0
    assert abs(st2["L_px"] / st["L_px"] - 20.0) < 0.5, (st["L_px"], st2["L_px"])
    assert st2["n_sub"] == int(np.ceil(st2["L_px"] / 0.5)) + 1 == 4, st2
    # the default is the pin again since the evening of 2026-12-06 (diagnostics/2026-12-06_sim_vibration_blur/: no static
    # softness or vibration on the real camera, and the flight frames' extra edge spread is not exposure-shaped); 3.5 ms
    # (the stand-in of part of that day): 35x the travel
    assert cs.EXPOSURE_MS == cs.FLOWN_EXPOSURE_MS
    _o, _t, st3 = STAGE.frame(img, Z, [0.1, 0.2, 0.3], [1.0, 0.0, 0.5], cs.shutter(exposure_ms=3.5), cs.sensor_dict(seed=1), frame=5)
    assert abs(st3["L_px"] / st["L_px"] - 35.0) < 1.0, (st["L_px"], st3["L_px"])
    assert st3["n_sub"] == int(np.ceil(st3["L_px"] / 0.5)) + 1, st3


def test_exposure_blurs_without_brightening():
    """The stage's exposure moves the blur, not the brightness (2026-12-06: why 0185's brightness holds at every stage
    exposure, the 2 ms pin, the day's 3.5 ms stand-in and the 15 ms worst case): each row is the mean over the exposure's
    instants and the sensor's level does not see the exposure (gain 1, camera_stage.exposure_gain "fixed"). Fast yaw over the far texture, no noise: the frame's mean luma stays within
    1 DN of 82 from 0.1 to 15 ms (measured 82.14, 82.15, 82.20, 82.58; the real camera's ladder brightens 42 % from 2 to 5 ms)
    while its gradient energy falls with the exposure."""
    img, Z = scene_planes()
    luma, grad = [], []
    for T in (0.1, cs.FLOWN_EXPOSURE_MS, 3.5, 15.0):
        out, _t, st = STAGE.frame(img, Z, [0.0, 1.5, 0.0], [0, 0, 0], cs.shutter(exposure_ms=T),
                                  cs.sensor_dict(seed=1, noise=False), frame=5)
        y = out[200:880, 300:1620].astype(float) @ np.array([0.114, 0.587, 0.299])
        luma.append(float(y.mean()))
        grad.append(float(np.mean(np.abs(np.diff(y, axis=1)))))
    assert max(luma) - min(luma) < 1.0, luma
    assert grad[0] > grad[1] > grad[2] > grad[3], grad


# ------------------------------------------------------------------------- the GPU stage ---
# camera_stage_cuda.cu against the CPU Stage above (its reference): the same source map, the same
# picture, the same sensor without its noise, the same noise statistics, and the scene's depth.

def _gpu():
    ok, why = N.gpu_available()
    if not ok:
        pytest.skip(f"no GPU stage: {why}")
    return cs.GpuCameraStage(CAM)


GPU_CASES = {
    "rotation 800 deg/s": (dict(far_z=10.0), [0.5, -3.0, 14.0], [0, 0, 0]),
    "occluder at 15 m/s": (dict(near=(3.0, 0.6, 0.45, 0.0, 0.0)), [0, 0, 0], [15.0, 0, 0]),
    "fast, near": (dict(near=(4.0, 1.0, 1.0, 0.3, 0.0)), [2.0, -8.0, 10.0], [3.0, -2.0, 15.0]),
}


@pytest.mark.parametrize("case", sorted(GPU_CASES))
def test_gpu_source_map_is_the_cpu_one(case):
    G = _gpu()
    kw, w, v = GPU_CASES[case]
    _img, Z = scene_planes(**kw)
    sh = cs.shutter(exposure_ms=0.0)
    mx, my, st, kind = STAGE.source_map(Z, w, v, sh)
    G.set_depth(Z)
    gx, gy, gst, gkind = G.source_map(w, v, sh)
    e = np.hypot(gx - mx, gy - my)
    # single precision against double: rounding (measured 2026-10-14: 6e-5 px median, under 1e-3 everywhere)
    assert float(np.median(e)) < 1e-3 and float(np.quantile(e, 0.9999)) < 0.01, (float(np.median(e)), float(e.max()))
    assert float((kind == gkind).mean()) > 0.9999, float((kind == gkind).mean())
    assert gst["holes"] == st["holes"] and gst["stretched"] == st["stretched"], (gst, st)


def test_gpu_picture_is_the_cpu_one():
    G = _gpu()
    img, Z = scene_planes(near=(4.0, 1.0, 1.0, 0.3, 0.0))
    G.set_depth(Z)
    w, v = [2.0, -8.0, 10.0], [3.0, -2.0, 15.0]
    lin, st = STAGE.expose(img, Z, w, v, cs.shutter())
    glin, gst = G.expose(img, w, v, cs.shutter())
    d = np.abs(glin - lin)
    # cv::remap's 1/32 px weights against the GPU's exact bilinear: hundredths of a level, a few
    # levels on the red edge's pixels (measured: mean 0.005, 99.9th percentile 0.08 DN)
    assert float(d.mean()) < 0.03 and float(np.quantile(d, 0.999)) < 0.5, (float(d.mean()), float(np.quantile(d, 0.999)))
    assert gst["n_sub"] == st["n_sub"], (gst, st)


def test_gpu_sensor_is_the_cpu_one_without_the_noise():
    G = _gpu()
    img, Z = scene_planes(near=(4.0, 1.0, 1.0, 0.3, 0.0))
    lin, _ = STAGE.expose(img, Z, [0.2, 0.1, 0.0], [0.5, 0, 1.0], cs.shutter())
    sd = {k: x for k, x in cs.sensor_dict(noise=False).items() if k != "source"}
    a = N.apply_sensor(lin, sd, 0, 8)
    b = G.native.sensor(lin, sd, 0)
    d = np.abs(a.astype(int) - b.astype(int))
    # the PSF and the chroma blur in single precision on both sides, summed in another order: a
    # level where a value sits on a rounding edge (measured: at most 2, on 2e-5 of the values)
    assert int(d.max()) <= 2 and float((d > 0).mean()) < 1e-4, (int(d.max()), float((d > 0).mean()))


def test_gpu_noise_variance_is_a_times_level():
    G = _gpu()
    import sensor_sim as ss
    lin = np.full((CAM.height, CAM.width, 3), 100.0, np.float32)
    s = dict(a=0.5, b=0.0, psf_sigma=0.0, chroma_sigma=0.0, yuv420=False, seed=7)
    out = G.native.sensor(lin, s, 3)
    var = float(np.var(ss.to_linear(out)))
    assert abs(var / (0.5 * 100.0) - 1) < 0.03, var
    assert np.array_equal(out, G.native.sensor(lin, s, 3))          # the same frame, the same noise
    assert not np.array_equal(out, G.native.sensor(lin, s, 4))      # another frame, another


def test_scene_depth_is_exact_and_the_gpu_agrees():
    """A wall of two triangles 7 m ahead (planar depth 7 everywhere it covers), a floor 1.5 m down,
    the backdrop's sphere from inside: the CPU ray cast to 1e-9, the GPU's to 1e-5 relative."""
    G = _gpu()
    tri = np.array([[7.0, -40.0, -30.0], [7.0, 40.0, -30.0], [7.0, 40.0, -0.5],
                    [7.0, -40.0, -30.0], [7.0, 40.0, -0.5], [7.0, -40.0, -0.5]], np.float32).reshape(-1)
    scene = dict(tri=tri.tolist(), mesh_first=[0], mesh_count=[2], mesh_box=[7.0, -40.0, -30.0, 7.0, 40.0, -0.5],
                 floor=True, floor_half=45.0, sphere=True, sphere_c=[0.0, 0.0, -1.35], sphere_r=45.0, far_m=200.0)
    # the camera at 1.5 m, looking north, level: OpenCV right = east, down = down, optical = north
    R = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
    c = np.array([0.0, 0.0, -1.5])
    z = N.scene_depth(scene, STAGE.pin, R.reshape(-1).tolist(), c.tolist(), 8)
    j, i = np.mgrid[0:H, 0:W]
    y = (j - CY) / F
    # rows looking above the wall's bottom edge (d = -0.5, 1.0 m above the camera's height... below it)
    wall = 1.5 + 7.0 * y < 1.0 - 1e-6           # the wall's foot is 1.0 m below the camera at 7 m: y < 1/7
    assert float(np.abs(z[wall] - 7.0).max()) < 1e-5, float(np.abs(z[wall] - 7.0).max())
    floor = (y > 1.0 / 7.0 + 1e-6) & (y * 45 > 1.5)        # past the wall's foot, on the floor (within the square)
    want = 1.5 / y[floor]
    assert float(np.abs(z[floor] - want).max() / want.max()) < 1e-6
    G.native.set_scene(scene)
    G.native.scene_depth(R.reshape(-1).tolist(), c.tolist())
    zg = G.native.depth()
    rel = np.abs(zg - z) / z
    assert float(np.median(rel)) < 1e-6 and float(rel.max()) < 1e-4, (float(np.median(rel)), float(rel.max()))


def test_chroma_420_is_a_block_mean_and_bilinear_back():
    """A red field right of an EVEN column: its 2 x 2 blocks are whole, so the chroma stays sharp
    there but the bilinear back spreads it a pixel either side; right of an ODD column the edge
    block is half red, its chroma half. OpenCV's BGR2YUV_I420 (4.5.4) took each block's top-left
    pixel instead (no filter): a one-pixel red line on an odd column vanished entirely."""
    img = np.zeros((8, 8, 3), np.uint8)
    img[:, 3] = (0, 0, 255)                       # a red line on an odd column
    out = N.chroma_420(img)
    import cv2
    ycc_in = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(int)
    ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb).astype(int)
    # the line's own column keeps luma and about half its Cr excess (the block mean, then the bilinear)
    assert abs(int(ycc[4, 3, 0]) - int(ycc_in[4, 3, 0])) <= 2
    cr = ycc[4, :, 1] - 128
    assert 0.3 * (ycc_in[4, 3, 1] - 128) < cr[3] < 0.8 * (ycc_in[4, 3, 1] - 128), cr
    assert cr[2] > 10 and cr[4] > 10 and abs(cr[0]) <= 2 and abs(cr[7]) <= 2, cr
    # the top-left sampler would have dropped it: block (2, 3)'s top-left is column 2, black
    i420 = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2YUV_I420), cv2.COLOR_YUV2BGR_I420)
    assert int(cv2.cvtColor(i420, cv2.COLOR_BGR2YCrCb)[4, 3, 1]) - 128 < 0.25 * (ycc_in[4, 3, 1] - 128)


def analytic_plane_map2(omega, alpha, vel, acc, n, d, readout_s):
    """analytic_plane_map with the motion to second order: at tau the camera has turned by the
    rotation vector omega tau + alpha tau^2 / 2 and moved by v tau + a tau^2 / 2."""
    xr, yr = out_rays()
    tau_r = row_tau(np.arange(CAM.height, dtype=float), readout_s)
    mx = np.empty_like(xr)
    my = np.empty_like(yr)
    n = np.asarray(n, float)
    for r in range(CAM.height):
        tau = tau_r[r]
        th = np.asarray(omega, float) * tau + 0.5 * np.asarray(alpha, float) * tau * tau
        Rm = rodrigues(th, 1.0)
        dvec = np.asarray(vel, float) * tau + 0.5 * np.asarray(acc, float) * tau * tau
        rr = np.stack([xr[r], yr[r], np.ones(CAM.width)], 0)
        Rr = Rm @ rr
        lam = (d - n @ dvec) / (n @ Rr)
        P = lam * Rr + dvec[:, None]
        mx[r] = F * P[0] / P[2] + CX
        my[r] = F * P[1] / P[2] + CY
    return mx, my


def test_second_order_motion_matches_the_closed_form():
    """Alex's racing line turns its rate by up to 3000 deg/s^2 (52 rad/s^2): with alpha and the
    acceleration the source map is still the closed form's, and alpha is not a no-op (the top and
    bottom rows move by its f alpha tau^2 / 2 ~ 0.8 px against the constant-rate map)."""
    omega, alpha = [0.3, -1.8, 0.5], [10.0, 50.0, -20.0]
    vel, acc = [2.0, -1.0, 12.0], [5.0, 8.0, -14.0]
    nrm = np.array([0.1, -0.2, 1.0])
    nrm /= np.linalg.norm(nrm)
    _img, Z = scene_planes(tilt=(nrm, 5.0))
    mx, my, _st, _k = STAGE.source_map(Z, omega, vel, cs.shutter(), 0.0, alpha, acc)
    ax, ay = analytic_plane_map2(omega, alpha, vel, acc, nrm, 5.0, R_MS * 1e-3)
    err = np.hypot(mx - ax, my - ay)[interior()]
    assert float(np.max(err)) < 0.01, float(np.max(err))
    m1x, m1y, _s, _k = STAGE.source_map(Z, omega, vel, cs.shutter())
    d = np.hypot(mx - m1x, my - m1y)
    assert 0.5 < float(d[2].max()) < 1.5 and float(d[539:541].max()) < 0.01, (float(d[2].max()), float(d[539:541].max()))
    ok, _why = N.gpu_available()
    if ok:
        G = cs.GpuCameraStage(CAM)
        G.set_depth(Z)
        gx, gy, _gs, _gk = G.source_map(omega, vel, cs.shutter(), 0.0, alpha, acc)
        assert float(np.quantile(np.hypot(gx - mx, gy - my), 0.9999)) < 0.01


# ------------------------------------------------------------------ the 2026-10-23 options ----
def test_options_off_change_nothing():
    """gain 1, vignette 0 given explicitly: the same bytes as without the keys (the step is skipped)."""
    rng = np.random.default_rng(9)
    lin = rng.uniform(4.0, 250.0, (120, 160, 3)).astype(np.float32)
    s = dict(a=0.3, b=0.0, psf_sigma=1.2, chroma_sigma=2.0, yuv420=True, seed=5)
    assert np.array_equal(N.apply_sensor(lin, s, 2, 4), N.apply_sensor(lin, dict(s, gain=1.0, vignette=0.0), 2, 4))
    assert cs.sensor_dict() == cs.sensor_dict(gain=1.0, noise_gain=1.0, vignette=0.0)
    assert cs.exposure_gain(12.5) == (1.0, 1.0)


def test_gain_and_vignette_scale_the_signal_above_black():
    import sensor_sim as ss
    beta = ss.BETA
    lin = np.full((101, 201, 3), 100.0, np.float32)
    base = dict(yuv420=False, gamma=ss.GAMMA, beta=beta)
    out = ss.to_linear(N.apply_sensor(lin, dict(base, gain=1.5), 0, 2))
    want = 255 * beta + (100.0 - 255 * beta) * 1.5
    assert abs(float(np.median(out)) - want) < 1.5, (float(np.median(out)), want)
    v = ss.to_linear(N.apply_sensor(lin, dict(base, vignette=0.3), 0, 2))
    centre, corner = float(v[50, 100, 1]), float(v[0, 0, 1])
    assert abs(centre - 100.0) < 1.0 and abs(corner - (255 * beta + (100.0 - 255 * beta) * 0.7)) < 1.5, (centre, corner)
    with pytest.raises(Exception):
        N.apply_sensor(lin, dict(base, gain=0.0), 0, 2)


def test_exposure_gain_modes():
    # ae: the gain absorbs the exposure (brightness held) down to the gain floor; noise with the gain
    assert cs.exposure_gain(5.0, "ae", ref_exposure_ms=2.0, ref_gain=4.0) == pytest.approx((1.0, 0.4))
    sig, nz = cs.exposure_gain(15.0, "ae", ref_exposure_ms=2.0, ref_gain=4.0)
    assert sig == pytest.approx(7.5 / 4.0) and nz == pytest.approx(0.25)          # gain floor 1: brighter
    assert cs.exposure_gain(5.0, "manual", ref_exposure_ms=2.0) == pytest.approx((2.5, 1.0))
    d0, d1 = cs.sensor_dict(), cs.sensor_dict(noise_gain=0.5, gain=1.2, vignette=0.2)
    assert d1["a"] == pytest.approx(d0["a"] * 0.5) and d1["gain"] == 1.2 and d1["vignette"] == 0.2
    with pytest.raises(ValueError):
        cs.exposure_gain(5.0, "auto")


def test_gpu_gain_vignette_is_the_cpu_one():
    G = _gpu()
    img, Z = scene_planes(near=(4.0, 1.0, 1.0, 0.3, 0.0))
    lin, _ = STAGE.expose(img, Z, [0.2, 0.1, 0.0], [0.5, 0, 1.0], cs.shutter())
    sd = {k: x for k, x in cs.sensor_dict(noise=False, gain=1.3, vignette=0.25).items() if k != "source"}
    a = N.apply_sensor(lin, sd, 0, 8)
    b = G.native.sensor(lin, sd, 0)
    d = np.abs(a.astype(int) - b.astype(int))
    assert int(d.max()) <= 2 and float((d > 0).mean()) < 1e-3, (int(d.max()), float((d > 0).mean()))


# ------------------------------------------------------ match flight sharpness (2026-12-06; one setting 2026-12-07) ----
# camera_stage.hpp FlightSharpness: real flight frames lose sharpness beyond what motion blur explains, cause unknown; this
# makes the sim's frames as sharp as real flight frames (plant/flight_sharpness_fit.json, fitted on 0135 only, the same for
# every drone): a per-frame anisotropic Gaussian on top of the PSF, drawn from (seed, frame) at the drone's speed.

def _lsf_var(out8, axis):
    """The edge-spread variance (px^2) of a straight step along `axis` (1: a vertical edge, the x profile), in linear light."""
    import sensor_sim as ss
    lin = ss.to_linear(out8).astype(float)[..., 1]
    prof = lin.mean(axis=0) if axis == 1 else lin.mean(axis=1)
    d = np.abs(np.diff(prof))
    x = np.arange(len(d)) + 0.5
    m = (d * x).sum() / d.sum()
    return float((d * (x - m) ** 2).sum() / d.sum())


def test_flight_sharpness_python_twin_is_the_cpp():
    fs = cs.flight_sharpness_load()
    rng = np.random.default_rng(12)
    for _ in range(3000):
        seed, frame, v = int(rng.integers(0, 2 ** 63)), int(rng.integers(0, 2 ** 40)), float(rng.uniform(0, 4))
        assert N.flight_sharpness_u(seed, frame) == cs.flight_sharpness_u(seed, frame)
        assert N.flight_sharpness_draw(fs, v, seed, frame) == pytest.approx(cs.flight_sharpness_draw(fs, v, seed, frame), abs=1e-12,
                                                                            rel=1e-12)


def test_flight_sharpness_draw_is_deterministic_and_follows_the_fit():
    fs = cs.flight_sharpness_load()
    assert cs.flight_sharpness_draw(fs, 1.8, 3, 77) == cs.flight_sharpness_draw(fs, 1.8, 3, 77)
    u = np.array([cs.flight_sharpness_u(0, k) for k in range(20000)])
    assert 0 < u.min() and u.max() < 1 and abs(float(np.median(u)) - 0.5) < 0.02
    assert np.histogram(u, 10, (0, 1))[0].min() > 1800                  # uniform, not clumped
    assert cs.flight_sharpness_u(0, 5) != cs.flight_sharpness_u(1, 5) and cs.flight_sharpness_u(0, 5) != cs.flight_sharpness_u(0, 6)
    a = np.array([cs.flight_sharpness_draw(fs, 2.0, 0, k) for k in range(20000)])
    for ax, key in ((0, "var_x"), (1, "var_y")):                     # full level: the fitted quantile function
        q = np.percentile(a[:, ax], [25, 50, 75])
        assert q == pytest.approx(np.interp([0.25, 0.5, 0.75], fs["u"], fs[key]), abs=0.15), (key, q)
    assert cs.flight_sharpness_draw(fs, 0.2, 0, 9) == (0.0, 0.0)        # hover: none
    half = cs.flight_sharpness_draw(fs, 0.55, 0, 9)
    full = cs.flight_sharpness_draw(fs, 2.0, 0, 9)
    assert half == pytest.approx((0.5 * full[0], 0.5 * full[1]))         # the speed ramp
    assert cs.flight_sharpness_draw(None, 2.0, 0, 9) == (0.0, 0.0)


def test_flight_sharpness_is_one_fit_for_every_drone():
    fs = cs.flight_sharpness_load()
    assert fs["source"] == "tools/ros2/plant/flight_sharpness_fit.json" and len(fs["sha256"]) == 64
    assert all(np.diff(fs["u"]) > 0) and all(np.diff(fs["var_x"]) >= 0) and all(np.diff(fs["var_y"]) >= 0)
    assert min(fs["var_x"] + fs["var_y"]) >= 0 and max(fs["var_x"] + fs["var_y"]) <= 40
    assert not hasattr(cs, "flight_blur_for") and not hasattr(cs, "PLANT_DIR")     # no per-drone lookup left
    assert "flight_sharpness" not in cs.sensor_dict()                    # the bare sensor (offline checks): off unless given
    d = cs.sensor_dict(flight_sharpness=fs, seed=4)
    s = cs.frame_sensor(d, 2.0, 11)
    assert "flight_sharpness" not in s and "source" not in s and "sha256" not in s
    assert (s["extra_var_x"], s["extra_var_y"]) == cs.flight_sharpness_draw(fs, 2.0, 4, 11)
    with pytest.raises(Exception):
        N.flight_sharpness_draw(dict(fs, var_x=fs["var_x"][::-1]), 1.0, 0, 0)    # not a quantile function


def _draw_cases():
    rng = np.random.default_rng(2026)
    cases = [(int(rng.integers(0, 2 ** 63)), int(rng.integers(0, 2 ** 40)), float(rng.uniform(0, 4))) for _ in range(5000)]
    return cases + [(0, k, 2.0) for k in range(2000)] + [(7, k, 0.55) for k in range(500)]


def test_flight_sharpness_draws_are_byte_identical_to_the_gollum_path():
    """The rename and the decoupling (2026-12-07) change no draw: the sha256 of 7,500 draws, Python and C++, and of their u, are
    pinned to the values the gollum path (camera_stage.flight_blur_for("gollum"), origin/main 4aa11ef) gave in WSL; the picture
    is a function of the draw (apply_sensor is unchanged), checked on the four frames the old path drew."""
    import hashlib
    fs = cs.flight_sharpness_load()
    cases = _draw_cases()
    sha = lambda a: hashlib.sha256(np.ascontiguousarray(np.array(a, np.float64)).tobytes()).hexdigest()  # noqa: E731
    assert sha([cs.flight_sharpness_draw(fs, v, s, f) for s, f, v in cases]) == \
        "20ed3d8e5269b97c9fb798cca5206fb4660ccbb405bb2238d379b7e72d9a1def"
    assert sha([N.flight_sharpness_draw(fs, v, s, f) for s, f, v in cases]) == \
        "17d6292d58b51162a1a025af1865997076436233830fef36b425b4bac0563758"
    assert sha([cs.flight_sharpness_u(s, f) for s, f, _ in cases]) == sha([N.flight_sharpness_u(s, f) for s, f, _ in cases]) == \
        "c2116e7cdaa051d655f5a891732ab8367e1d8a39061c227d242e81427cd0843b"
    d = cs.sensor_dict(flight_sharpness=fs, seed=7)
    old = [(3, 0.2, 0.0, 0.0), (11, 0.55, 0.8099624831768233, 1.26479990975585), (12, 2.0, 0.813, 0.0), (40, 3.1, 0.813, 0.0)]
    rng = np.random.default_rng(10)
    lin = rng.uniform(4.0, 250.0, (120, 160, 3)).astype(np.float32)
    for k, v, vx, vy in old:
        s = cs.frame_sensor(d, v, k)
        assert (s.get("extra_var_x", 0.0), s.get("extra_var_y", 0.0)) == (vx, vy)
        ref = {key: x for key, x in cs.sensor_dict(seed=7).items() if key != "source"}
        assert np.array_equal(N.apply_sensor(lin, s, k, 4), N.apply_sensor(lin, dict(ref, extra_var_x=vx, extra_var_y=vy), k, 4))


def _bundle(drone):
    """The least bundle gazebo_world.stage_file reads (the test camera, one gate, the plain look), for `drone`."""
    return dict(drone=drone, vision=dict(camera=dict(width=CAM.width, height=CAM.height), tap_width=CAM.width,
                                         detector=dict(detect=dict(K=np.asarray(CAM.K, float).tolist(),
                                                                   dist=[float(x) for x in CAM.dist]))),
                est=dict(host=dict(camera_tilt_rad=float(CAM.tilt)), cam_offset=[float(x) for x in CAM.lever],
                         gates=[dict(p=[5.0, 0.0, -1.5], axis=[1.0, 0.0, 0.0])]),
                sim=dict(gate=dict(outer=1.5, inner=1.0, depth=0.1)))


def test_stage_file_matches_flight_sharpness_for_any_drone(tmp_path):
    """(a) The stage file carries the one fit whatever the bundle's drone (frodo, a new airframe, none), not only gollum."""
    import json
    import gazebo_world as gw
    fs = cs.flight_sharpness_load()
    sensors = []
    for drone in ("gollum", "frodo", "airframe_1", ""):
        p = str(tmp_path / f"stage_{drone or 'none'}.json")
        gw.stage_file(_bundle(drone), p)
        sensors.append(json.load(open(p, encoding="utf-8"))["sensor"])
        assert sensors[-1]["flight_sharpness"] == fs, drone
    assert all(s == sensors[0] for s in sensors)
    p = str(tmp_path / "stage_off.json")
    gw.stage_file(_bundle("frodo"), p, match_flight_sharpness=False)            # off only when asked
    assert "flight_sharpness" not in json.load(open(p, encoding="utf-8"))["sensor"]


def test_missing_flight_sharpness_fit_refuses_to_start(tmp_path):
    """(b) The setting on and its fit file missing (or unreadable): the stage file is not written and the run refuses."""
    import gazebo_world as gw
    missing = str(tmp_path / "no_such_fit.json")
    with pytest.raises(RuntimeError, match="refuses to start"):
        cs.flight_sharpness_load(missing)
    bad = tmp_path / "bad_fit.json"
    bad.write_text('{"u": [0.5]}', encoding="utf-8")
    with pytest.raises(RuntimeError, match="refuses to start"):
        cs.flight_sharpness_load(str(bad))
    b = _bundle("frodo")
    p = tmp_path / "stage.json"
    with pytest.raises(RuntimeError, match="refuses to start"):
        gw.stage_file(b, str(p), flight_sharpness_fit=missing)
    assert not p.exists()
    with pytest.raises(RuntimeError, match="no sensor model"):
        gw.stage_file(b, str(p), sensor=False)                           # on, with nothing to apply it in: refuses too
    gw.stage_file(b, str(p), sensor=False, match_flight_sharpness=False)   # explicitly off: no fit needed


def test_flight_sharpness_zero_is_the_psf_alone():
    rng = np.random.default_rng(10)
    lin = rng.uniform(4.0, 250.0, (120, 160, 3)).astype(np.float32)
    s = dict(a=0.3, b=0.0, psf_sigma=1.2, chroma_sigma=2.0, yuv420=True, seed=5)
    assert np.array_equal(N.apply_sensor(lin, s, 2, 4), N.apply_sensor(lin, dict(s, extra_var_x=0.0, extra_var_y=0.0), 2, 4))
    with pytest.raises(Exception):
        N.apply_sensor(lin, dict(s, extra_var_x=-1.0), 2, 4)


@pytest.mark.parametrize("vx,vy", [(4.0, 0.0), (0.0, 6.0), (2.5, 9.0)])
def test_flight_sharpness_adds_its_variance_per_axis(vx, vy):
    import sensor_sim as ss
    lin = np.full((240, 240, 3), 30.0, np.float32)
    lin[:, 120:] = 180.0                                                   # a vertical edge: the x profile
    lin2 = np.full((240, 240, 3), 30.0, np.float32)
    lin2[120:, :] = 180.0                                                  # a horizontal edge: the y profile
    base = dict(psf_sigma=1.2, yuv420=False, gamma=ss.GAMMA, beta=ss.BETA)
    for img, ax, want in ((lin, 1, vx), (lin2, 0, vy)):
        v0 = _lsf_var(N.apply_sensor(img, base, 0, 2), ax)
        v1 = _lsf_var(N.apply_sensor(img, dict(base, extra_var_x=vx, extra_var_y=vy), 0, 2), ax)
        assert v1 - v0 == pytest.approx(want, abs=0.25), (ax, v0, v1, want)


def test_gpu_flight_sharpness_is_the_cpu_one():
    G = _gpu()
    img, Z = scene_planes(near=(4.0, 1.0, 1.0, 0.3, 0.0))
    lin, _ = STAGE.expose(img, Z, [0.2, 0.1, 0.0], [0.5, 0, 1.0], cs.shutter())
    for vx, vy in ((3.0, 0.0), (0.4, 11.0), (14.0, 25.0)):
        sd = dict({k: x for k, x in cs.sensor_dict(noise=False).items() if k != "source"}, extra_var_x=vx, extra_var_y=vy)
        a = N.apply_sensor(lin, sd, 0, 8)
        b = G.native.sensor(lin, sd, 0)
        d = np.abs(a.astype(int) - b.astype(int))
        assert int(d.max()) <= 2 and float((d > 0).mean()) < 1e-3, (vx, vy, int(d.max()), float((d > 0).mean()))
