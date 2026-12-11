"""tools/ros2: the simulated camera (sim_camera.py) and the ground-truth corners (gt_corners.py),
offline: no Gazebo.

    python3 -m pytest -q -p no:cacheprovider tools/ros2/test_gt_corners.py
"""
import math
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gt_corners as gc   # noqa: E402
import sim_camera as sc   # noqa: E402

# calibration/gollum/camera_intrinsics.json, as the brief states it
FX, FY, CX, CY = 1267.531247318257, 1263.8911853410805, 975.2170813794786, 514.2445641223181


@pytest.fixture(scope="module")
def cam():
    return sc.Camera.for_drone("gollum")


@pytest.fixture(scope="module")
def gates():
    return gc.load_gates()


def body_pose_for_camera(cam, c_world, R_world_cv):
    """The drone's (p, R_wb) that puts the camera's centre at c_world with these OpenCV axes."""
    R_wb = R_world_cv @ cam.R_body_cv.T
    return c_world - R_wb @ cam.lever, R_wb


def looking_along(fwd, roll=0.0):
    """OpenCV camera axes (columns right, down, forward) looking along `fwd` (NED), level, then
    rolled by `roll` about the optical axis."""
    f = np.asarray(fwd, float) / np.linalg.norm(fwd)
    right = np.cross(np.array([0.0, 0.0, 1.0]), f)      # down x forward = right (NED)
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    c, s = math.cos(roll), math.sin(roll)
    r2, d2 = c * right + s * down, -s * right + c * down
    return np.column_stack([r2, d2, f])


def pose_fn(p, R):
    return lambda t: (p, R)


# ---- the camera ---------------------------------------------------------------------------

def test_the_camera_is_gollums_calibration(cam):
    assert cam.width == 1920 and cam.height == 1080
    assert (cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]) == (FX, FY, CX, CY)
    assert np.allclose(cam.dist, [0.07699069998321811, -0.2624513511893813, -0.002876392639068613,
                                  0.00019867308035915373, 0.22977398976136928])
    assert math.degrees(cam.tilt) == pytest.approx(-2.2) and np.allclose(cam.lever, [0.12, 0.02, 0.013])


def test_the_mount_matches_the_detectors_camera_to_body_rotation(cam):
    """gate_detector._camera_to_body: body = (ct x + st z, y, -st x + ct z) for a camera vector
    (x forward, y right, z down). R_body_cv's columns are OpenCV's (right, down, forward)."""
    ct, st = math.cos(cam.tilt), math.sin(cam.tilt)
    for vec in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.5, 0.8]):
        x, y, z = vec
        detector = np.array([ct * x + st * z, y, -st * x + ct * z])
        ours = cam.R_body_cv @ np.array([y, z, x])        # (fwd, right, down) -> OpenCV (right, down, fwd)
        assert np.allclose(ours, detector, atol=1e-15)
    # tilt -2.2 deg: the optical axis points 2.2 deg BELOW the body's x axis (z down)
    fwd = cam.R_body_cv[:, 2]
    assert math.degrees(math.atan2(fwd[2], fwd[0])) == pytest.approx(2.2)


def test_the_gazebo_mount_is_the_same_rotation(cam):
    """gazebo_world.py: the sensor at rpy (0, -tilt, 0) in the FLU link; Gazebo's camera looks
    along its +x, right is its -y, down its -z. Turned into FRD (y, z flipped) it is R_body_cv."""
    b = -cam.tilt
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])   # FLU, about y
    flu_to_frd = np.diag([1.0, -1.0, -1.0])
    fwd, right, down = (flu_to_frd @ Ry @ np.array(v) for v in ([1, 0, 0], [0, -1, 0], [0, 0, -1]))
    assert np.allclose(np.column_stack([right, down, fwd]), cam.R_body_cv, atol=1e-15)


def test_the_render_is_the_field_and_ten_percent(cam):
    W, H, f, cx, cy, hfov = cam.render_pinhole()
    xmin, xmax, ymin, ymax, _ = cam.field_norm()
    # the distorted picture's undistorted extent: 37.57 deg left, 36.66 right, 22.00 up, 24.19 down
    assert [round(math.degrees(math.atan(abs(v))), 2) for v in (xmin, xmax, ymin, ymax)] == [37.57, 36.66, 22.0, 24.19]
    assert (W, H, f, cx, cy) == (2230, 1272, FX, 1114.5, 635.5)
    assert math.degrees(hfov) == pytest.approx(82.67, abs=0.01)


def test_the_distort_map_inverts_opencvs_model(cam):
    """For each output pixel the map's pinhole pixel, pushed through cv2.projectPoints, lands
    back on that output pixel: to 2.5e-4 px over the whole picture (every 7th pixel). The map is
    float32 (cv2.remap's), whose spacing at 2230 px is 2.4e-4 px: the arithmetic is exact, the
    storage rounds."""
    mx, my = cam.distort_map()
    W, H, f, cxr, cyr, _ = cam.render_pinhole()
    v, u = np.mgrid[0:cam.height:7, 0:cam.width:7]
    xn, yn = (mx[v, u] - cxr) / f, (my[v, u] - cyr) / f
    obj = np.stack([xn.ravel(), yn.ravel(), np.ones(xn.size)], axis=1)
    img, _ = cv2.projectPoints(obj, np.zeros(3), np.zeros(3), cam.K, cam.dist)
    err = np.abs(img.reshape(-1, 2) - np.stack([u.ravel(), v.ravel()], axis=1))
    assert err.max() < 2.5e-4, f"largest {err.max():.2e} px"
    # and the whole picture samples inside the render, the 10 % margin left over on every side:
    # x 139.5 .. 2057.8 of 2230, y 123.4 .. 1204.9 of 1272
    assert (round(float(mx.min()), 1), round(float(mx.max()), 1)) == (139.5, 2057.8)
    assert (round(float(my.min()), 1), round(float(my.max()), 1)) == (123.4, 1204.9)


def test_a_rendered_dot_lands_where_the_labels_put_it(cam):
    """The relay's arithmetic offline: dots drawn into a pinhole picture (Gaussian, sigma 1.2 px)
    at the pinhole projection of world points, distorted with distort_image, found by centroid:
    within 0.05 px of gt_corners' projection, out to the picture's corners."""
    W, H, f, cxr, cyr, _ = cam.render_pinhole()
    p, R = body_pose_for_camera(cam, np.zeros(3), looking_along([1, 0, 0]))
    Kr = np.array([[f, 0, cxr], [0, f, cyr], [0, 0, 1.0]])
    uv_true, pts = [], []
    for un in np.linspace(40, cam.width - 40, 7):
        for vn in np.linspace(40, cam.height - 40, 5):
            xy = cam.undistort_norm(np.array([(un - CX) / FX, (vn - CY) / FY]))
            Xc = np.array([xy[0], xy[1], 1.0]) * 4.0
            pts.append(cam.centre(p, R) + cam.R_world_cv(R) @ Xc)
            uv_true.append((un, vn))
    pts = np.array(pts)
    uv_lab, ok, _ = cam.project(pts, p, R)
    assert ok.all() and np.abs(uv_lab - np.array(uv_true)).max() < 1e-6
    img = np.zeros((H, W), np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    for X in pts:
        q = Kr @ cam.to_cam(X[None], p, R)[0]
        u0, v0 = q[0] / q[2], q[1] / q[2]
        sl = (slice(int(v0) - 8, int(v0) + 9), slice(int(u0) - 8, int(u0) + 9))
        img[sl] += np.exp(-((xx[sl] - u0) ** 2 + (yy[sl] - v0) ** 2) / (2 * 1.2 ** 2))
    out = cam.distort_image(img)
    err = []
    for (u, v) in uv_lab:
        sl = (slice(int(round(v)) - 7, int(round(v)) + 8), slice(int(round(u)) - 7, int(round(u)) + 8))
        w = out[sl].astype(float)
        uc = (w * np.arange(sl[1].start, sl[1].stop)[None, :]).sum() / w.sum()
        vc = (w * np.arange(sl[0].start, sl[0].stop)[:, None]).sum() / w.sum()
        err.append(math.hypot(uc - u, vc - v))
    assert max(err) < 0.05, f"largest {max(err):.3f} px"


# ---- the corners --------------------------------------------------------------------------

def head_on(cam, gate, rng, face_offset=0.0):
    a = gate["axis"]
    c = gate["p"] + face_offset * a - rng * a
    return body_pose_for_camera(cam, c, looking_along(a))


def test_head_on_at_5_m_the_outer_square_is_its_known_size(cam, gates):
    """Gate 1 from 5 m to its mid face, head-on, an ideal lens: the outer side is
    2.69875 m x fx / 5 m = 684.15 px wide and x fy / 5 m = 682.19 px tall; the opening 379.90 x 378.81."""
    g1 = gates[0]
    ideal = sc.Camera(cam.width, cam.height, cam.K, np.zeros(5), cam.tilt, cam.lever)
    p, R = head_on(ideal, g1, 5.0)
    out = gc.Labeller(ideal, gates, face="mid").frame(pose_fn(p, R), 0.0)
    g = next(o for o in out if o["gate_id"] == 0)
    uv = g["uv"]
    for sq, side in ((slice(4, 8), gc.GATE_OUTER_M), (slice(0, 4), gc.GATE_INNER_M)):
        tl, tr, br, bl = uv[sq]
        assert tr[0] - tl[0] == pytest.approx(side * FX / 5.0, abs=0.5)          # 684.15 / 379.90
        assert br[0] - bl[0] == pytest.approx(side * FX / 5.0, abs=0.5)
        assert bl[1] - tl[1] == pytest.approx(side * FY / 5.0, abs=0.5)          # 682.19 / 378.81
        assert br[1] - tr[1] == pytest.approx(side * FY / 5.0, abs=0.5)
        # centred on the principal point
        assert uv[sq].mean(axis=0) == pytest.approx([CX, CY], abs=1e-6)
    assert 2.69875 * FX / 5.0 == pytest.approx(684.15, abs=0.005)
    assert g["range_outer"] == pytest.approx(5.0, abs=1e-9)
    # the mid-plane's outer corners are behind the frame's own front half from here (the ray to
    # each crosses the front face 1.336 m out, inside the bar), the opening's are seen: v 1 / v 2
    assert g["v"].tolist() == [2, 2, 2, 2, 1, 1, 1, 1]
    front = next(o for o in gc.Labeller(ideal, gates, face="front").frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    assert (front["v"] == 2).all() and front["range_outer"] == pytest.approx(4.95, abs=1e-9)


def test_head_on_with_the_real_lens_is_opencvs_projection(cam, gates):
    """The same view through Gollum's distortion: every corner equals cv2.projectPoints of it
    to 1e-6 px, and the outer top side is the ideal 684.15 px times the lens's radial factor at
    its corners (1.006357 at r^2 0.1457: 688.50 px) plus p1's tangential term (2 p1 x y at each
    corner, +1.06 px across): 689.56 px."""
    g1 = gates[0]
    p, R = head_on(cam, g1, 5.0)
    g = next(o for o in gc.Labeller(cam, gates, face="mid").frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    X = gc.corners_world(g1, 0.0)
    Rc, c = cam.R_world_cv(R), cam.centre(p, R)
    rvec, _ = cv2.Rodrigues(Rc.T)
    img, _ = cv2.projectPoints(X, rvec, -Rc.T @ c, cam.K, cam.dist)
    img = img.reshape(-1, 2)
    for k in range(8):
        assert np.min(np.linalg.norm(img - g["uv"][k], axis=1)) < 1e-6
    tl, tr = g["uv"][4], g["uv"][5]
    assert tr[0] - tl[0] == pytest.approx(689.56, abs=0.01)


def test_the_slots_are_image_canonical(cam, gates):
    """Rolled 25 deg the square is a diamond-ish quad and the slots still follow the rule: TL the
    smallest u+v, TR the largest u-v, BR the largest u+v, BL the smallest u-v, both squares."""
    g1 = gates[0]
    a = g1["axis"]
    p, R = body_pose_for_camera(cam, g1["p"] - 6.0 * a, looking_along(a, roll=math.radians(25)))
    g = next(o for o in gc.Labeller(cam, gates).frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    for sq in (g["uv"][0:4], g["uv"][4:8]):
        s, d = sq[:, 0] + sq[:, 1], sq[:, 0] - sq[:, 1]
        assert (np.argmin(s), np.argmax(d), np.argmax(s), np.argmin(d)) == (0, 1, 2, 3)
    # and the inner square sits inside the outer, slot by slot toward the centre
    c = g["uv"][4:8].mean(axis=0)
    assert all(np.linalg.norm(g["uv"][k] - c) < np.linalg.norm(g["uv"][k + 4] - c) for k in range(4))


def test_a_rear_view_is_v1_and_keeps_image_canonical_slots(cam, gates):
    """From 5 m behind gate 1 (the side the course leaves by) every corner is in the picture,
    v 1 by default and v 2 with rear_v 2; the face toward the camera is the back one (range 4.95 m
    to the outer centre at 5 m from the frame's mid-plane... the camera is placed 5 m from the back
    face); the slots are image-canonical, not the front view's mirrored."""
    g1 = gates[0]
    a = g1["axis"]
    p, R = body_pose_for_camera(cam, g1["p"] + (5.0 + gc.GATE_DEPTH_M / 2) * a, looking_along(-a))
    g = next(o for o in gc.Labeller(cam, gates).frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    assert g["rear"] and (g["v"] == 1).all()
    assert g["range_outer"] == pytest.approx(5.0, abs=1e-9)
    tl, tr, br, bl = g["uv"][4:8]
    assert tl[0] < tr[0] and bl[0] < br[0] and tl[1] < bl[1] and tr[1] < br[1]
    g2 = next(o for o in gc.Labeller(cam, gates, rear_v=2).frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    assert (g2["v"] == 2).all() and np.allclose(g2["uv"], g["uv"])


def test_gate_2_behind_gate_1_is_hidden_where_gate_1s_right_bar_is(cam, gates):
    """5.5 m before gate 1 on its axis, gate 2 is 15.0 m ahead and 1.9 m to the right: its right
    half (lateral 2.65-3.25 m at 15 m) is behind gate 1's right bar (the opening's edge is 2.04 m
    out at that range, the frame's 3.68 m), its left half seen through the opening. So the inner
    and outer TR and BR are v 1, TL and BL v 2; gate 1 itself all v 2."""
    g1, g2w = gates[0], gates[1]
    a = g1["axis"]
    c = g1["p"] - 5.5 * a
    p, R = body_pose_for_camera(cam, c, looking_along(a))
    out = {o["gate_id"]: o for o in gc.Labeller(cam, gates).frame(pose_fn(p, R), 0.0)}
    assert float(np.dot(g2w["p"] - c, a)) == pytest.approx(15.0, abs=0.05)
    assert (out[0]["v"] == 2).all()
    assert out[1]["v"].tolist() == [2, 1, 1, 2, 2, 1, 1, 2]
    # and with gate 1 taken out of the world, gate 2 is seen whole
    alone = {o["gate_id"]: o for o in gc.Labeller(cam, gates[1:]).frame(pose_fn(p, R), 0.0)}
    assert (alone[1]["v"] == 2).all()


def test_a_corner_outside_the_picture_is_v0_and_nan(cam, gates):
    """4 m before gate 1, 1.8 m to the right of its centre: the outer left corners are 38.6 deg to
    the left, past the picture's 37.6, so v 0 and NaN; the rest (the inner left at 32.8 deg) in it."""
    g1 = gates[0]
    a, h, _u = gc.gate_axes(g1)
    p, R = body_pose_for_camera(cam, g1["p"] - 4.0 * a + 1.8 * h, looking_along(a))
    g = next(o for o in gc.Labeller(cam, gates).frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    v0 = g["v"] == 0
    assert v0.tolist() == [False, False, False, False, True, False, False, True]
    assert np.isnan(g["uv"][v0]).all() and np.isfinite(g["uv"][~v0]).all()


def test_project_then_solvepnp_recovers_the_pose(cam, gates):
    """Gate 1's outer square from 6 m, 20 deg off its axis, rolled 5 deg, through the real lens:
    cv2.solvePnP (IPPE_SQUARE, the distorted pixels with distCoeffs) gives the camera's position
    in the gate's frame to 1 cm and its rotation to 0.05 deg. With exact pixels it is 0.012 mm and
    under 1e-4 deg: solvePnP's own undistortion of the points (fixed-point iterations) is the rest."""
    g1 = gates[0]
    a, h, u = gc.gate_axes(g1)
    yaw = math.radians(20)
    fwd = math.cos(yaw) * a + math.sin(yaw) * h
    c = g1["p"] - gc.GATE_DEPTH_M / 2 * a - 6.0 * fwd
    p, R = body_pose_for_camera(cam, c, looking_along(fwd, roll=math.radians(5)))
    g = next(o for o in gc.Labeller(cam, gates, face="front").frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    assert (g["v"][4:] == 2).all()
    s = gc.GATE_OUTER_M / 2
    obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)     # IPPE_SQUARE's order
    ok, rvec, tvec = cv2.solvePnP(obj, g["uv"][4:8].reshape(-1, 1, 2), cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    assert ok
    Rgc, _ = cv2.Rodrigues(rvec)                       # gate -> camera
    cam_in_gate = -Rgc.T @ tvec.ravel()
    # the truth: the gate's frame is x along h (right in the picture), y up, z = -a (toward the camera)
    G = np.column_stack([h, u, -a])
    centre = g1["p"] - gc.GATE_DEPTH_M / 2 * a
    truth = G.T @ (c - centre)
    assert np.linalg.norm(cam_in_gate - truth) < 0.01
    R_true = cam.R_world_cv(R).T @ G                   # gate -> camera
    ang = math.degrees(math.acos(np.clip((np.trace(Rgc @ R_true.T) - 1) / 2, -1, 1)))
    assert ang < 0.05
    assert np.linalg.norm(cam_in_gate - truth) < 1e-4 and ang < 1e-3


# ---- the trajectory ------------------------------------------------------------------------

def test_hermite_and_slerp_interpolate_a_known_motion():
    """A climbing turn sampled at 50 Hz: p = (r cos wt, r sin wt, -c t), v its derivative, yaw =
    wt + pi/2. Between samples the Hermite position is within 1e-5 m of the motion (linear would be
    r w^2 h^2 / 8 = 2.5e-4 m off) and the slerped yaw within 1e-9 rad."""
    r, w, c = 2.0, 0.5 * math.pi, 0.3
    T = np.arange(0, 4.0001, 0.02)
    p = np.stack([r * np.cos(w * T), r * np.sin(w * T), -c * T], axis=1)
    v = np.stack([-r * w * np.sin(w * T), r * w * np.cos(w * T), -c * np.ones_like(T)], axis=1)
    q = np.array([sc.euler_to_quat(0.0, 0.0, w * t + math.pi / 2) for t in T])
    tr = gc.Trajectory(T, p, v, q)
    worst_p = worst_y = 0.0
    for t in np.linspace(0.013, 3.987, 157):
        pp, RR = tr(t)
        worst_p = max(worst_p, np.linalg.norm(pp - [r * math.cos(w * t), r * math.sin(w * t), -c * t]))
        yaw = math.atan2(RR[1, 0], RR[0, 0])
        worst_y = max(worst_y, abs((yaw - (w * t + math.pi / 2) + math.pi) % (2 * math.pi) - math.pi))
    assert worst_p < 1e-5 and worst_y < 1e-9


def test_the_rolling_shutter_moves_a_corner_by_speed_times_row_time(cam, gates):
    """Sliding right at 4 m/s, 5 m from gate 1, with a 20 ms readout: a corner on row v is seen
    v/1080 x 20 ms later, so it sits 4 m/s x that x fx / 5 m further left than the global
    shutter's: at the outer BL (row 857) 4 x 0.01587 x 1267.5 / 5 = 16.1 px."""
    g1 = gates[0]
    a, h, _u = gc.gate_axes(g1)
    p0, R = head_on(cam, g1, 5.0, face_offset=-gc.GATE_DEPTH_M / 2)
    T = np.array([-1.0, 1.0])
    tr = gc.Trajectory(T, np.stack([p0 + t * 4.0 * h for t in T]), np.stack([4.0 * h] * 2), np.stack([sc.rot_to_quat(R)] * 2))
    glob = next(o for o in gc.Labeller(cam, gates).frame(tr, 0.0) if o["gate_id"] == 0)
    roll = next(o for o in gc.Labeller(cam, gates, readout_s=0.020).frame(tr, 0.0) if o["gate_id"] == 0)
    du = roll["uv"][:, 0] - glob["uv"][:, 0]
    row_t = roll["uv"][:, 1] / cam.height * 0.020
    expected = -4.0 * row_t * FX / 5.0                 # small-motion, ignoring the lens's local scale
    assert np.allclose(du, expected, rtol=0.03, atol=0.05)
    assert du[7] == pytest.approx(-16.1, abs=0.3)


# ---- the outputs ---------------------------------------------------------------------------

def test_the_parquet_is_the_archives_labels_schema(tmp_path):
    """A short straight run at gate 1 (0.5 s at 30 frames a second, 16 frames) written with the
    LABELS_SCHEMA columns and types the archive's tools/learned/label/schema.py declares."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    T = np.array([0.0, 0.5])
    g1 = gc.load_gates()[0]
    cam = sc.Camera.for_drone("gollum")
    p0, R = head_on(cam, g1, 8.0)
    q = sc.rot_to_quat(R)
    path = tmp_path / "flight.npz"
    X = np.zeros((2, 17))
    X[0, 0:3], X[1, 0:3] = p0, p0 + g1["axis"] * 1.0
    X[:, 3:6] = g1["axis"] * 2.0
    X[:, 6:10] = q
    np.savez(path, t=T, x=X)
    assert gc.main(["--truth", str(path), "--fps", "30", "--scenario", "unit", "--out", str(tmp_path)]) == 0
    t = pq.read_table(tmp_path / "labels_sim_unit.parquet")
    expected = [("session_id", pa.string(), False), ("drone", pa.string(), False), ("calib_sha1", pa.string(), False),
                ("split", pa.string(), False), ("frame_id", pa.int32(), False), ("gate_id", pa.int32(), False),
                ("kpt_idx", pa.int8(), False), ("x", pa.float64(), False), ("y", pa.float64(), False),
                ("v", pa.int8(), False), ("conf", pa.float32(), False), ("source", pa.string(), False),
                ("derive_mode", pa.string(), True), ("verified", pa.string(), False),
                ("range_m_inner", pa.float32(), True), ("range_m_outer", pa.float32(), True),
                ("max_reproj_inner_px", pa.float32(), True), ("max_reproj_outer_px", pa.float32(), True),
                ("reject_reason", pa.string(), True)]
    assert [(f.name, f.type, f.nullable) for f in t.schema] == expected
    df = t.to_pandas()
    assert sorted(df.frame_id.unique()) == list(range(16))
    assert set(df.source) == {"sim"} and set(df.verified) == {"sim"} and set(df.session_id) == {"sim_unit"}
    assert len(df) % 8 == 0 and (df.groupby(["frame_id", "gate_id"]).size() == 8).all()
    f0 = df[(df.frame_id == 0) & (df.gate_id == 0)]
    assert (f0.v == 2).all() and f0.range_m_outer.iloc[0] == pytest.approx(8.0 - gc.GATE_DEPTH_M / 2, abs=1e-5)
    archive = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "AIGP-Physical-Qualifier",
                           "tools", "learned", "label", "schema.py")
    if os.path.exists(archive):                       # the archive beside this checkout: the schema itself
        import importlib.util
        spec = importlib.util.spec_from_file_location("archive_schema", archive)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert t.schema.equals(mod.LABELS_SCHEMA)
    import csv
    with open(tmp_path / "truth.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 16 and {r["complete"] for r in rows} == {"1"}


def test_hold_takes_the_pose_of_the_step_rendered():
    """Gazebo's pose (gz_pose_log.py) every 10 ms step, changing at 20 ms: at a picture rendered at
    0.030 s (a step's own stamp) the pose is that step's, 0.020 s's sample; at 0.0349 still it."""
    T = np.array([0.00, 0.01, 0.02, 0.03, 0.04])
    P = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]], float)
    q = np.array([sc.euler_to_quat(0, 0, y) for y in (0.0, 0.0, 0.1, 0.1, 0.2)])
    tr = gc.Trajectory(T, P, np.zeros((5, 3)), q, hold=True)
    for t, n_exp, yaw_exp in ((0.030, 1.0, 0.1), (0.0349, 1.0, 0.1), (0.040, 2.0, 0.2), (0.0199999999, 1.0, 0.1), (0.0195, 0.0, 0.0)):
        p, R = tr(t)
        assert p[0] == n_exp and math.atan2(R[1, 0], R[0, 0]) == pytest.approx(yaw_exp, abs=1e-12), t


def test_silhouette_puts_the_opening_on_the_far_face(cam, gates):
    """Head-on from 5 m to the mid-plane, an ideal lens, face `silhouette`: the outer square on the
    near face (2.69875 x fx / 4.95 = 691.06 px), the opening on the far one (1.4986 x fx / 5.05 =
    376.14 px), all eight seen (the far edge through the opening)."""
    g1 = gates[0]
    ideal = sc.Camera(cam.width, cam.height, cam.K, np.zeros(5), cam.tilt, cam.lever)
    p, R = head_on(ideal, g1, 5.0)
    g = next(o for o in gc.Labeller(ideal, gates, face="silhouette").frame(pose_fn(p, R), 0.0) if o["gate_id"] == 0)
    assert g["uv"][5, 0] - g["uv"][4, 0] == pytest.approx(691.06, abs=0.01)
    assert g["uv"][1, 0] - g["uv"][0, 0] == pytest.approx(376.14, abs=0.01)
    assert (g["v"] == 2).all()
