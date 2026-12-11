"""tools/quad: the generic model, the spline's timing, the controller.

    python3 -m pytest -q -p no:cacheprovider tools/quad/test_quad.py      # ~15 s
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(os.path.dirname(HERE)), "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import camera    # noqa: E402
import fly       # noqa: E402
import model     # noqa: E402
import timing    # noqa: E402

G = model.G


@pytest.fixture(scope="module")
def P():
    return model.load()


# ---- the model ------------------------------------------------------------------------------

def test_rotor_constants_from_the_prop_data(P):
    # k_f = C_T rho D^4 / (4 pi^2), k_m = C_P rho D^5 / (8 pi^3): the UIUC 8x4's 0.098 and 0.040
    assert P.kf == pytest.approx(0.098 * 1.225 * 0.2032 ** 4 / (4 * math.pi ** 2))
    assert P.km / P.kf == pytest.approx(0.040 * 0.2032 / (2 * math.pi * 0.098))
    assert 5.0e-6 < P.kf < 5.4e-6 and 0.012 < P.km / P.kf < 0.014
    assert P.omega_hover == pytest.approx(math.sqrt(P.mass * G / (4 * P.kf)))
    assert 3.5 < P.twr < 5.0                                   # an 8-inch racer's, not a camera ship's


def test_mixer_signs(P):
    assert np.allclose(P.A @ P.A_inv, np.eye(4))
    # positive roll (FRD: right side down) from the left rotors (y < 0: rear-left, front-left)
    T, tau = model.wrench(P, np.sqrt(np.array([0.0, 0.0, 1.0, 1.0]) / P.kf))
    assert tau[0] > 0 and abs(tau[1]) < 1e-12
    # nose up from the front rotors
    T, tau = model.wrench(P, np.sqrt(np.array([1.0, 0.0, 0.0, 1.0]) / P.kf))
    assert tau[1] > 0 and abs(tau[0]) < 1e-12
    # yaw right from the rotors whose reaction yaws right (front-right, rear-left)
    T, tau = model.wrench(P, np.sqrt(np.array([1.0, 0.0, 1.0, 0.0]) / P.kf))
    assert tau[2] > 0 and np.allclose(tau[:2], 0.0)


def test_hover_is_an_equilibrium(P):
    for yaw in (0.0, 1.0, -2.5):
        x = model.hover_state(P, [1.0, 2.0, -3.0], yaw)
        xd = model.deriv(P, x, np.full(4, P.omega_hover))
        assert np.allclose(xd, 0.0, atol=1e-9)
        y = x
        for _ in range(1000):                                   # a second, open loop
            y = model.step(P, y, np.full(4, P.omega_hover), 0.001)
        assert np.linalg.norm(y[0:3] - x[0:3]) < 1e-9


def test_tilted_thrust_accelerates_and_drag_limits_it(P):
    # 30 deg nose down, thrust holding the height: the body accelerates north, then the drag holds it
    q = np.array([math.cos(math.radians(-15)), 0.0, math.sin(math.radians(-15)), 0.0])
    T = P.mass * G / math.cos(math.radians(30))
    a = model.accel(P, q, np.zeros(3), T)
    assert a[0] == pytest.approx(G * math.tan(math.radians(30)), rel=1e-9) and abs(a[2]) < 1e-9
    v_fast = np.array([15.0, 0.0, 0.0])
    assert model.accel(P, q, v_fast, T)[0] < a[0] - 2.0


# ---- the timing -----------------------------------------------------------------------------

def test_u_interval_against_brute_force():
    rng = np.random.default_rng(7)
    A, fmin, cos_t = 30.0, 2.5, math.cos(math.radians(55))
    us = np.linspace(-150.0, 150.0, 300001)
    for _ in range(300):
        e = rng.normal(size=3)
        e /= np.linalg.norm(e)
        c = rng.normal(size=3) * rng.uniform(0, 25)
        lo, hi, ok = timing.u_interval(e[None], c[None], A, fmin, cos_t)
        f = us[:, None] * e + c
        fn = np.linalg.norm(f, axis=1)
        up = -f[:, 2]
        feas = (fn <= A) & (up >= fmin) & (up >= cos_t * fn)
        if not feas.any():
            assert not ok[0] or hi[0] - lo[0] < 2e-3
            continue
        assert ok[0]
        assert lo[0] == pytest.approx(us[feas].min(), abs=2e-3) and hi[0] == pytest.approx(us[feas].max(), abs=2e-3)


class Line:
    """A straight, level path: s and pts tables as course_path's."""

    def __init__(self, length=40.0, n=2001):
        self.s = np.linspace(0.0, length, n)
        self.pts = np.stack([self.s, np.zeros(n), np.full(n, -1.5)], axis=1)
        self.length = self.s_end = length


def test_a_straight_line_is_timed_within_the_limits(P):
    lim = timing.Limits()
    f = timing.fit(Line(), P, lim)
    assert f.v[0] == 0.0 and f.v[-1] == 0.0 and np.all(f.v[1:-1] > 0.0)
    assert np.all(f.v <= f.v_bb + 1e-12) and np.all(f.v_bb <= f.v_mvc + 1e-9)
    tr = f.sample(500.0)
    assert f.feasible(tr)
    # level and straight: the tilt is the limit that binds, and the low-pass leaves it within a few degrees
    assert np.max(tr["tilt_deg"]) == pytest.approx(lim.tilt_max_deg, abs=4.0)
    assert np.max(np.abs(tr["p"][:, 1:] - tr["p_spline"][:, 1:])) < 1e-9
    # rest to rest under g tan(55 deg) can do no better than bang-bang without drag
    a_max = G * math.tan(math.radians(lim.tilt_max_deg))
    assert f.duration > 2.0 * math.sqrt(40.0 / a_max)


@pytest.fixture(scope="module")
def course_fit(P):
    path = fly.course(1.35)
    f = timing.fit(path, P, timing.Limits())
    return path, f, f.sample(1000.0)


def test_the_whole_course_is_flyable(P, course_fit):
    path, f, tr = course_fit
    assert f.s[-1] == pytest.approx(path.s_end)
    assert f.feasible(tr), "\n".join(f.report(tr))
    assert np.max(np.linalg.norm(tr["p"] - tr["p_spline"], axis=1)) < 0.05      # the low-pass stays on the spline (3.4 cm)
    assert np.max(tr["tilt_deg"]) < f.lim.tilt_max_deg + 0.5                     # and keeps the tilt (a positive kernel)
    assert np.max(np.degrees(np.linalg.norm(tr["w"], axis=1))) < 600.0   # 490 at 50 deg (333 at 55 deg, 400 deg/s)
    assert 30.0 < f.duration < 60.0                                             # 274 m of two laps


def test_the_attitude_is_the_thrust_and_turns_little_about_it(course_fit):
    _, f, tr = course_fit
    zb = tr["R"][:, :, 2]
    assert np.allclose(zb, -tr["f"] / np.linalg.norm(tr["f"], axis=1)[:, None], atol=1e-9)
    assert np.allclose(np.einsum("nij,nik->njk", tr["R"], tr["R"]), np.eye(3), atol=1e-9)
    assert np.max(np.abs(np.degrees(tr["w"][:, 2]))) <= f.lim.yaw_rate_max_dps + 1.0


def test_the_fake_camera_sees_what_is_ahead_in_its_cone():
    import handoff
    h = handoff.Heading(fly.course(1.35))
    g = next(x for x in h.gates if x["label"] == "1")
    ax = np.array([g["axis"][0], g["axis"][1], 0.0]) / np.hypot(g["axis"][0], g["axis"][1])
    yaw = math.atan2(ax[1], ax[0])
    level = model.rot(model.quat_of_yaw(yaw))
    assert "1" in h.seen(g["p"] - 5.0 * ax, level)                     # 5 m short of it, nose on it
    assert "1" not in h.seen(g["p"] + 5.0 * ax, level)                 # past it: behind the camera
    sideways = model.rot(model.quat_of_yaw(yaw + math.radians(50)))
    assert "1" not in h.seen(g["p"] - 5.0 * ax, sideways)              # 50 deg off the nose: outside 35
    assert "1" not in h.seen(g["p"] - 30.0 * ax, level)                # past 25 m


def pitched(yaw, pitch_deg):
    """Body to world of a heading `yaw` and a pitch, nose up positive."""
    th = math.radians(pitch_deg)
    Ry = np.array([[math.cos(th), 0.0, math.sin(th)], [0.0, 1.0, 0.0], [-math.sin(th), 0.0, math.cos(th)]])
    return model.rot(model.quat_of_yaw(yaw)) @ Ry


# ---- the camera -----------------------------------------------------------------------------

def test_the_camera_looks_along_its_tilt():
    cam = camera.Camera(fx=1000.0, fy=1000.0, cx=960.0, cy=540.0, width=1920, height=1080, tilt_deg=20.0,
                        offset=[0.1, 0.0, 0.0])
    p, R = np.zeros((1, 3)), pitched(0.0, 0.0)[None]
    # level, nose north: a point 20 deg up the axis from the lens is the picture's centre
    X = np.array([[0.1 + 10.0, 0.0, -10.0 * math.tan(math.radians(20.0))]])
    u, v, z = cam.project(p, R, X)
    assert u[0] == pytest.approx(960.0) and v[0] == pytest.approx(540.0) and z[0] > 10.0
    # pitched 20 deg nose down, the axis is level: a point dead ahead at the lens's height is the centre
    Rd = pitched(0.0, -20.0)[None]
    lens = Rd[0] @ cam.offset
    u, v, _ = cam.project(p, Rd, lens[None] + [[10.0, 0.0, 0.0]])
    assert u[0] == pytest.approx(960.0) and v[0] == pytest.approx(540.0)
    # right is +u, down is +v; behind is not in the picture
    u, v, _ = cam.project(p, Rd, lens[None] + [[10.0, 1.0, 1.0]])
    assert u[0] > 960.0 and v[0] > 540.0
    assert not cam.in_picture(p, Rd, [[-10.0, 0.0, 0.0]])[0]


def test_gollums_camera_from_its_calibration():
    cam = camera.load("gollum")
    assert (cam.width, cam.height) == (1920, 1080) and cam.tilt_deg == pytest.approx(-2.2)
    across, up, down = cam.fov_deg()
    assert 70.0 < across < 78.0 and 20.0 < up < 25.0 and 22.0 < down < 26.0
    assert camera.load("gollum", tilt_deg=20.0).tilt_deg == 20.0 and camera.load("sim").fx == 320.0


def test_pitched_at_speed_only_a_tilted_camera_keeps_the_gate():
    import handoff
    h0 = handoff.Heading(fly.course(1.35))
    g = next(x for x in h0.gates if x["label"] == "1")
    ax = np.array([g["axis"][0], g["axis"][1], 0.0]) / np.hypot(g["axis"][0], g["axis"][1])
    yaw = math.atan2(ax[1], ax[0])
    p = g["p"] - 10.0 * ax                                            # 10 m short, at the gate's height
    level, down40 = pitched(yaw, 0.0), pitched(yaw, -40.0)
    mount = handoff.Heading(fly.course(1.35), camera=camera.load("gollum"))
    up20 = handoff.Heading(fly.course(1.35), camera=camera.load("gollum", tilt_deg=20.0))
    assert "1" in h0.seen(p, down40)                                  # the cone has no height
    assert "1" in mount.seen(p, level) and "1" not in mount.seen(p, down40)
    assert "1" in up20.seen(p, level) and "1" in up20.seen(p, down40)


def test_the_course_at_40_deg_sees_more_with_the_camera_tilted_up(P):
    path = fly.course(1.35)
    f = timing.fit(path, P, timing.Limits(tilt_max_deg=40.0))
    _, s, p, R = fly.camera_frames(f.sample(1000.0))
    vis = {c: camera.visibility(camera.load("gollum", tilt_deg=c), path, s, p, R) for c in (-2.2, 20.0)}
    assert vis[20.0]["seen"] > vis[-2.2]["seen"] + 0.2 and vis[20.0]["whole"] > vis[-2.2]["whole"]
    # the gate under 9t has no approach: it is never 3 m away while it is next
    assert {lab for _, lab, n, *_ in vis[20.0]["crossings"] if n == 0} == {"9b"}


def test_gazebo_draws_the_flights_camera():
    import gz_show
    bundle = {"est": {"host": {"camera_tilt_rad": 0.0253}, "cam_offset": [0.0, 0.0, 0.0]},
              "vision": {"tap_width": 640, "camera": {"width": 1920, "height": 1080, "fps": 30},
                         "detector": {"detect": {"K": [[320.0, 0, 320.0], [0, 320.0, 180.0], [0, 0, 1]], "dist": [0.0] * 5}}}}
    b, tilt = gz_show.fpv_camera(bundle, {})                            # a flight without a camera
    assert b == bundle and tilt == pytest.approx(math.degrees(0.0253))
    cam = camera.load("gollum", tilt_deg=20.0)
    F = dict(cam_K=np.array([cam.fx, cam.fy, cam.cx, cam.cy]), cam_size=np.array([cam.width, cam.height]),
             cam_tilt_deg=cam.tilt_deg, cam_offset=cam.offset)
    b, tilt = gz_show.fpv_camera(bundle, F)
    assert tilt == 20.0 and b["est"]["host"]["camera_tilt_rad"] == pytest.approx(math.radians(20.0))
    assert b["vision"]["detector"]["detect"]["K"][0][0] == pytest.approx(cam.fx / 3.0)
    assert bundle["est"]["host"]["camera_tilt_rad"] == 0.0253                # the bundle itself untouched
    assert gz_show.fpv_camera(bundle, F, tilt_deg=30.0)[1] == 30.0


# ---- the line -------------------------------------------------------------------------------

def test_a_line_moves_only_what_the_stack_lets_move():
    import line
    L = line.Line()
    same = L.make(np.zeros(L.n))
    for k0, k1 in zip(L.knots, same):                                   # x = 0: the knots as they are
        assert np.allclose(k0["pos_ned"], k1["pos_ned"]) and ("tangent_ned" in k0) == ("tangent_ned" in k1)
        if "tangent_ned" in k0:
            assert np.allclose(k0["tangent_ned"], k1["tangent_ned"], atol=1e-6)
    x = np.random.default_rng(3).normal(size=L.n)
    new = {k["name"]: k for k in L.make(x)}
    for k in L.knots:
        if "gate_id" in k:                                             # on the opening's centre, always
            assert np.allclose(new[k["name"]]["pos_ned"], k["pos_ned"])
            t = np.asarray(new[k["name"]]["tangent_ned"])
            assert math.degrees(math.asin(abs(t[2]))) <= 12.0 + 1e-9
    for i in range(7):                                                 # both laps fly one line
        assert new[f"via_g15_{i}"]["pos_ned"] == new[f"via_g4_{i}"]["pos_ned"]
    assert new["gate_11"]["tangent_ned"] == new["gate_0"]["tangent_ned"] == new["gate_22"]["tangent_ned"]
    assert new["via_g19_0"]["tangent_ned"] == [0.0, 0.0, 1.0]           # the half-loop's knot stays vertical


def test_the_arena_holds_todays_line_and_it_costs_its_time(P):
    import line
    n0, n1, e0, e1 = line.arena()
    assert (n0, n1, e0, e1) == pytest.approx((-20.34, 27.22, -0.99, 22.16), abs=0.01)
    L = line.Line()
    lim = timing.Limits(thrust_min=0.7, ds=0.1)
    cost = line.Cost(L, lim, line.arena(), 0.30)
    path = line.course_of(L.knots)
    pen = cost.penalties(path)
    assert pen["arena"] == 0.0 and pen["height"] == 0.0 and pen["frames"] == 0.0
    assert cost(np.zeros(L.n)) == pytest.approx(timing.fit(path, P, lim).duration)


def test_the_lines_camera_stand_in_sees_more_tilted_up_at_speed(P):
    import line
    path = fly.course(1.35)
    f = timing.fit(path, P, timing.Limits(tilt_max_deg=50.0, ds=0.1))
    share = {c: line.sight(f, path, camera.load("gollum", tilt_deg=c)) for c in (-2.2, 25.0)}
    assert 0.0 < share[-2.2] < share[25.0] - 0.2 and share[25.0] <= 1.0


def test_the_handoff_law_flies_the_course_with_its_nose_on_the_gates(P):
    import handoff
    path = fly.course(1.35)
    f = timing.fit(path, P, timing.Limits(thrust_min=0.7))
    tr = f.sample(1000.0, heading=handoff.Heading(path, rate_dps=90.0))
    # every crossing in order (lap 1, lap 2, and lap 3's gate 1); a step back is the law releasing a
    # handoff (the gate seen again before it was crossed), and only ever to the gate just handed away
    ks = [k for _, k, _ in tr["handoffs"]]
    assert sorted(set(ks)) == list(range(23)) and ks[0] == 0
    top = 0
    for k in ks[1:]:
        assert k in (top - 1, top, top + 1)               # the next crossing, a release, or back after one
        top = max(top, k)
    assert f.feasible(tr), "\n".join(f.report(tr))
    on = tr["yaw_gate"] != ""
    assert np.nanmedian(tr["nose_off_gate_deg"][on]) < 5.0
    assert np.max(np.abs(np.degrees(tr["w"][:, 2]))) <= f.lim.yaw_rate_max_dps + 1.0


# ---- the flight -----------------------------------------------------------------------------

def test_the_model_flies_to_gate_2_on_the_controller(P):
    path = fly.course(1.35, stop_after_gate="gate_2")
    f = timing.fit(path, P, timing.Limits())
    tr = f.sample(1000.0)
    X, ctl = fly.simulate(P, tr)
    n = len(tr["t"])
    err = np.linalg.norm(X[:n, 0:3] - tr["p"], axis=1)
    assert np.max(err) < 0.10 and np.median(err) < 0.03
    assert ctl.saturated == 0
    assert np.linalg.norm(X[-1, 0:3] - tr["p"][-1]) < 0.02 and np.linalg.norm(X[-1, 3:6]) < 0.05
    for label, clearance, _ in fly.clearance(X[:, 0:3], fly.gates(), P.radius):
        assert clearance > 0.3, f"gate {label}: {clearance:.3f} m"
