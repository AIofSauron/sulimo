"""sensor_sim.py and render_poses.py's exposure helpers: the numbers they must produce."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sensor_sim as ss  # noqa: E402


def test_tone_round_trip_and_endpoints():
    y = np.arange(256, dtype=float)
    back = ss.to_display(ss.to_linear(y))
    assert np.max(np.abs(back - y)) < 1e-9, np.max(np.abs(back - y))
    # lin(0) = 255 beta = 3.905 DN, lin(255) = 255, lin(128) from the vendored gamma
    assert abs(ss.to_linear(0) - 255 * 0.0153126705853613) < 1e-9
    assert abs(ss.to_linear(255) - 255.0) < 1e-9
    want = 255 * (0.0153126705853613 + (1 - 0.0153126705853613) * (128 / 255) ** 1.2411892385014884)
    assert abs(ss.to_linear(128) - want) < 1e-9, (ss.to_linear(128), want)


def test_identity_sensor_returns_the_picture():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (40, 60, 3), dtype=np.uint8)
    out = ss.Sensor().apply(img)
    assert np.array_equal(out, img), int(np.abs(out.astype(int) - img).max())


def test_noise_variance_is_a_times_linear_level():
    # a flat picture at value 128: the added variance in linear light must be a * lin(128)
    a = 0.5
    img = np.full((400, 400, 3), 128, np.uint8)
    lin = ss.to_linear(128)
    s = ss.Sensor(0.0, a, 0.0, seed=3)
    out = s.apply_linear(np.full(img.shape, lin, np.float32))
    var = float(np.var(ss.to_linear(out)))          # quantisation adds ~1/12 of a display step
    want = a * lin
    assert abs(var / want - 1) < 0.10, (var, want)


def test_clipping_per_channel():
    lin = np.zeros((2, 2, 3), np.float32)
    lin[..., 2] = 400.0
    lin[..., 0] = -50.0
    out = ss.Sensor().apply_linear(lin)
    assert out[..., 2].min() == 255 and out[..., 0].max() == 0 and out[..., 1].max() == 0, out[0, 0]


def test_psf_widens_a_step_by_its_sigma():
    lin = np.zeros((50, 200, 3), np.float32)
    lin[:, 100:] = 200.0
    out = ss.Sensor(2.0).apply_linear(lin).astype(float)
    row = ss.to_linear(out[25, :, 0])
    prof = (row - row[:50].mean()) / (row[150:].mean() - row[:50].mean())
    x10, x90 = np.interp(0.1, prof, np.arange(200)), np.interp(0.9, prof, np.arange(200))
    # 10-90 % of a Gaussian edge = 2 * 1.2816 sigma = 5.13 px at sigma 2
    assert abs((x90 - x10) - 5.126) < 0.25, x90 - x10


def test_rotvec_rodrigues_inverse():
    import render_poses as rp
    for r in ([0.1, -0.2, 0.3], [0, 0, 1e-9], [1.0, 0.5, -0.4]):
        r = np.array(r, float)
        back = rp.rotvec(rp.rodrigues(r))
        assert np.allclose(back, r, atol=1e-9), (back, r)


class _Poses:
    """A camera yawing at a constant rate about NED down, moving north at 2 m/s."""
    def __init__(self, rate):
        self.rate = rate

    def at_time(self, t, clamp=False):
        import venue_measure as vm
        return t, np.array([2.0 * t, 0.0, -1.5]), vm.rot_ned_frd(0.0, 0.0, self.rate * t), True


def test_exposure_motion_matches_a_known_spin():
    import render_poses as rp
    import sim_camera as sc
    cam = sc.Camera.for_drone("gollum")
    cam = sc.Camera(cam.width, cam.height, cam.K, cam.dist, 0.0, np.zeros(3))
    w, v = rp.exposure_motion(_Poses(math.radians(200)), cam, 0.0, 2e-3)   # heading 0 at the midpoint
    # level camera: down is OpenCV +y (x right, y down, z forward), so a yaw right (NED, positive
    # about down) is +200 deg/s about camera +y
    assert np.allclose(np.degrees(w), [0, 200, 0], atol=0.05), np.degrees(w)
    # moving north = forward = camera +z at 2 m/s
    assert np.allclose(v, [0, 0, 2.0], atol=0.01), v
    # 200 deg/s for 2 ms = 0.4 deg: 8.85 px at the centre, fx (1 + x^2) dtheta = 14.1 px at the side
    # edge (x = 0.77) before the lens distortion stretches it; measured 16.82
    L = rp.smear_px(cam, w, v, 2e-3, 8.0)
    assert 14.0 < L < 18.0, L


def test_parity_counts_no_hole_and_false_sightings():
    import pandas as pd
    import parity
    # 10 frames; v2: 3 no_hole rejects and 1 printed_on_red reject on a gate at 20 m, 2 rejects off
    # every gate; published: 4 on the 20 m gate, 2 off every gate (one offered and matched)
    rows = []
    for reason in ("no_hole: x", "no_hole(2)", "no_hole", "printed_on_red: y"):
        rows.append(dict(frame_id=1, src="v2", published=False, verdict="reject", verdict_reason=reason, gate=0, gate_range=20.0,
                         map_status=""))
    for _ in range(2):
        rows.append(dict(frame_id=2, src="v2", published=False, verdict="reject", verdict_reason="no_hole", gate=-1,
                         gate_range=float("nan"), map_status=""))
    for _ in range(4):
        rows.append(dict(frame_id=3, src="hsv", published=True, verdict=None, verdict_reason=None, gate=0, gate_range=20.0,
                         map_status="not_fed"))
    rows.append(dict(frame_id=4, src="hsv", published=True, verdict=None, verdict_reason=None, gate=-1, gate_range=float("nan"),
                     map_status="matched"))
    rows.append(dict(frame_id=4, src="hsv", published=True, verdict=None, verdict_reason=None, gate=-1, gate_range=float("nan"),
                     map_status="not_fed"))
    df = pd.DataFrame(rows)
    parity.corner_residual = lambda r, labs: float("nan")
    t = parity.table(df, list(range(10)), {})
    assert t["18-30"]["no_hole"] == 3, t["18-30"]["no_hole"]
    ng = t["no gate"]
    assert abs(ng["published_per_frame"] - 0.2) < 1e-12, ng
    assert abs(ng["false_share_of_published"] - 2 / 6) < 1e-12, ng
    assert ng["v2_rejects"] == 2 and ng["match_rate_of_offered"] == 1.0, ng


def test_chroma_blur_keeps_luma_and_spreads_colour():
    import cv2
    img = np.full((60, 120, 3), 128, np.uint8)
    img[:, 60:] = (40, 40, 200)                      # a red half
    out = ss.chroma_blur(img, 6.0)
    y0, y1 = (cv2.cvtColor(x, cv2.COLOR_BGR2YCrCb)[..., 0].astype(int) for x in (img, out))
    assert np.abs(y1 - y0).max() <= 1, np.abs(y1 - y0).max()
    cr = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)[30, :, 1].astype(float)
    cr0 = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[30, :, 1].astype(float)
    # 10-90 % of the Cr step: 2 x 1.2816 sigma = 15.4 px at sigma 6 (it was a 1 px step)
    p = (cr - cr0[0]) / (cr0[-1] - cr0[0])
    w = np.interp(0.9, p, np.arange(120)) - np.interp(0.1, p, np.arange(120))
    assert abs(w - 15.38) < 1.0, w


def test_chroma_noise_amplitude_by_luma_and_grain():
    import cv2
    img = np.full((540, 960, 3), 64, np.uint8)        # luma 64: the 64 level
    cn = {"sigma_px": 0.0, "levels": [12.0, 64.0, 164.0], "cr_std": [1.0, 6.0, 2.0], "cb_std": [1.0, 3.0, 1.0]}
    out = ss.chroma_noise(img, cn, np.random.default_rng(0))
    y = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb).astype(float)
    # Cr std 6 and Cb std 3 at luma 64 (after the 8-bit round trip and BGR conversion: within 5 %)
    assert abs(y[..., 1].std() - 6.0) < 0.3 and abs(y[..., 2].std() - 3.0) < 0.15, (y[..., 1].std(), y[..., 2].std())
    assert abs(y[..., 0].mean() - 64.0) < 0.5 and y[..., 0].std() < 1.5, (y[..., 0].mean(), y[..., 0].std())
    # with a grain, the std is the same and the noise is correlated: lag-1 correlation of a
    # Gaussian blur of 1.5 px is exp(-1 / (4 x 1.5^2)) = 0.895
    cn["sigma_px"] = 1.5
    y = cv2.cvtColor(ss.chroma_noise(img, cn, np.random.default_rng(1)), cv2.COLOR_BGR2YCrCb).astype(float)
    cr = y[..., 1] - y[..., 1].mean()
    r = (cr[:, 1:] * cr[:, :-1]).mean() / cr.var()
    assert abs(y[..., 1].std() - 6.0) < 0.4 and abs(r - 0.895) < 0.03, (y[..., 1].std(), r)


def test_rgb_noise_per_channel_variance_by_level():
    # a flat picture at 8-bit 128 (linear ~114 DN); R's table gives variance 25 there (std 5 linear
    # DN), G 4 (std 2), B 0: B comes back untouched, R and G with their own std in linear light
    img = np.full((540, 960, 3), 128, np.uint8)
    lev = float(ss.to_linear(128))
    rn = {"sigma_px": 0.0, "levels": [lev - 50, lev, lev + 50], "var": {"B": [0, 0, 0], "G": [9, 4, 1], "R": [64, 25, 4]}}
    out = ss.rgb_noise(img, rn, np.random.default_rng(0))
    lin = ss.to_linear(out.astype(float))
    assert np.all(out[..., 0] == 128), np.unique(out[..., 0])
    # 8-bit quantisation adds ~(slope/sqrt(12))^2: within 6 %
    assert abs(lin[..., 2].std() - 5.0) < 0.3 and abs(lin[..., 1].std() - 2.0) < 0.12, (lin[..., 2].std(), lin[..., 1].std())
    # the sensor model applies it last, and it is read from the fit file's rgb_noise
    sen = ss.Sensor(rgb_noise=rn, seed=3)
    out2 = sen.apply(img)
    assert np.all(out2[..., 0] == 128) and abs(ss.to_linear(out2[..., 2].astype(float)).std() - 5.0) < 0.3
