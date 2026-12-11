"""A hand-carried walk: the camera measurement against the flight detector's, and the synthetic walk (synthetic_walk.py) solved through the real loader."""
import json
import math
import re
import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import camera_measure as cm                           # noqa: E402
import gate_slam as gs                                # noqa: E402
from synthetic_walk import CALIB, TAP, TILT_ERROR, SIGMA_PX, camera, course, person_walk, write_walk  # noqa: E402,F401


def fit(p, truth, scale=True, z0=0.0):
    """Assign the solved landmarks to the truth's gates and fit; returns (plan rms, scale, heights error, n matched).
    z0: the truth's height (down) of the map's origin, the first keyframe, which a map with no stand heights measures from."""
    from scipy.optimize import linear_sum_assignment
    t_xy = np.array([c[:2] for _, c, _ in truth])
    t_z = np.array([c[2] for _, c, _ in truth]) - z0
    g = p.gates
    best = None
    for th0 in np.radians(np.arange(0, 360, 10)):
        c, s = math.cos(th0), math.sin(th0)
        q = (np.array([[c, -s], [s, c]]) @ g[:, :2].T).T
        q += t_xy.mean(axis=0) - q.mean(axis=0)
        # the height in the cost: the stacked 9t and 9b share a plan position, and only it can tell them apart
        ia, ib = linear_sum_assignment(np.linalg.norm(q[:, None, :] - t_xy[None, :, :], axis=2) + np.abs(g[:, None, 2] - t_z[None, :]))
        r, _, tr, _ = gs.fit_plan(g[ia, :2], t_xy[ib])
        e = (r @ g[ia, :2].T).T + tr - t_xy[ib]
        rms = float(np.sqrt((e ** 2).sum(axis=1).mean()))
        if best is None or rms < best[0]:
            best = (rms, ia, ib)
    rms, ia, ib = best
    _, sc, _, _ = gs.fit_plan(g[ia, :2], t_xy[ib], scale=True)
    r, sc2, tr, _ = gs.fit_plan(g[ia, :2], t_xy[ib], scale=True)
    e2 = sc2 * (r @ g[ia, :2].T).T + tr - t_xy[ib]
    return dict(rms=rms, scale=sc, rms_scaled=float(np.sqrt((e2 ** 2).sum(axis=1).mean())), z_err=float(np.sqrt(np.mean((g[ia, 2] - t_z[ib]) ** 2))), n=len(ia))


@pytest.fixture(scope="module")
def walk(tmp_path_factory):
    d = tmp_path_factory.mktemp("walk")
    truth = write_walk(d, seed=11)
    return d, truth


@pytest.fixture(scope="module")
def solved(walk):
    d, truth = walk
    fl = gs.load_walk(d)
    return fl, gs.run(fl, gs.walk_cfg()), truth


# --------------------------------------------------------------------------------- the camera
def _square_view(cam, dist_m, az_deg=0.0, off_axis=(0.0, 0.0), tip_deg=0.0):
    """A gate at `dist_m`, `off_axis` (rad, right and down) from the optical axis, turned `az_deg` about the vertical, rendered through the lens:
    its outer corners and truth (cv frame). `tip_deg`: the camera's pitch and roll against the gate, as a carried drone always has some."""
    a = math.radians(az_deg)
    tip = math.radians(tip_deg)
    r_cv = (cv2.Rodrigues(np.array([tip, 0.0, 0.0]))[0] @ cv2.Rodrigues(np.array([0.0, a, 0.0]))[0] @ cv2.Rodrigues(np.array([0.0, 0.0, tip]))[0]
            @ np.diag([1.0, -1.0, -1.0]))                                              # object y up in the picture, +z at the camera
    t = dist_m * np.array([math.sin(off_axis[0]), math.sin(off_axis[1]), math.cos(off_axis[0]) * math.cos(off_axis[1])])
    q = (r_cv @ cm.OBJ_OUTER.T).T + t
    uv, _ = cv2.projectPoints(q, np.zeros(3), np.zeros(3), cam.K, cam.dist)
    return uv.reshape(-1, 2), r_cv, t


def test_a_calibration_that_cannot_measure_is_refused():
    with pytest.raises(cm.CameraError):
        cm.Camera.from_json("{}", "empty")
    c = json.loads(CALIB.read_text())
    c["distortion_coefficients"] = [[0, 0, 0, 0, 0]]
    with pytest.raises(cm.CameraError, match="distortion"):
        cm.Camera.from_json(json.dumps(c), "pinhole")
    d = json.loads(CALIB.read_text())
    del d["camera_offset_body_m"]
    with pytest.raises(cm.CameraError):
        cm.Camera.from_json(json.dumps(d), "no lever arm")


def test_the_range_is_the_focal_length_times_the_gate():
    """Distance comes through the intrinsics: the same pixels through a focal length 2 % longer read 2 % further."""
    cam = camera()
    uv, _, _ = _square_view(cam, 9.0, 12.0, off_axis=(0.15, 0.04))
    a = cm.solve(cam, uv, cm.OBJ_OUTER, mid_plane=False)
    from dataclasses import replace
    b = cm.solve(replace(cam, fx=cam.fx * 1.02, fy=cam.fy * 1.02), uv, cm.OBJ_OUTER, mid_plane=False)
    ra, rb = np.linalg.norm(a["pos_body"] - cam.offset_body), np.linalg.norm(b["pos_body"] - cam.offset_body)
    assert abs(ra - 9.0) < 0.005
    assert abs(rb / ra - 1.02) < 0.003


def test_the_lever_arm_and_the_tilt_are_the_files():
    cam = camera()
    uv, _, t = _square_view(cam, 5.0)
    a = cm.solve(cam, uv, cm.OBJ_OUTER, mid_plane=False)
    want = cam.body_from_cv @ t + cam.offset_body
    assert np.linalg.norm(a["pos_body"] - want) < 1e-3
    # the normal points at the camera
    assert a["normal_body"][0] < -0.9


def test_the_covariance_matches_the_pixel_noise():
    """Noise through the solver scatters as the Jacobian says: the normalised error of a fix averages 3 (three position axes)."""
    cam = camera()
    rng = np.random.default_rng(3)
    uv, _, t = _square_view(cam, 8.0, 20.0)
    truth = cam.body_from_cv @ t + cam.offset_body
    nees = []
    for _ in range(200):
        s = cm.solve(cam, uv + rng.normal(0, 1.0, uv.shape), cm.OBJ_OUTER, sigma_px=1.0, mid_plane=False, hint_normal_body=cm.solve(cam, uv, cm.OBJ_OUTER)["normal_body"])
        e = s["pos_body"] - truth
        nees.append(e @ np.linalg.solve(s["cov_body"], e))
    assert 2.0 < float(np.mean(nees)) < 4.5


def test_an_upright_gate_from_a_level_camera_is_solved():
    """IPPE's closed form alone stalls on exactly this view, a metre off with nothing to show for it but the residual."""
    cam = camera()
    rng = np.random.default_rng(1)
    for _ in range(80):
        d, az, off = rng.uniform(3.0, 16.0), rng.uniform(-45.0, 45.0), (rng.uniform(-0.3, 0.3), rng.uniform(-0.1, 0.1))
        uv, _, t = _square_view(cam, d, az, off)
        if not ((uv > 2).all() and (uv[:, 0] < cam.width - 2).all() and (uv[:, 1] < cam.height - 2).all()):
            continue
        s = cm.solve(cam, uv, cm.OBJ_OUTER, mid_plane=False)
        assert s["reproj_px"] < 0.05 and np.linalg.norm(s["pos_body"] - (cam.body_from_cv @ t + cam.offset_body)) < 0.005 * d


def test_only_the_classical_square_fits_are_taken_for_a_square():
    """A wrong square is a wrong range: the opening is 1.8 x smaller than the border, so a mix-up reads 1.8 x wrong."""
    c4 = np.array([[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]])
    no_v2 = np.full((8, 2), np.nan), np.zeros(8)
    for m, obj in (("hsv+edges+solvepnp", cm.OBJ_OUTER), ("hsv+solvepnp", cm.OBJ_OUTER), ("hsv+inner-solvepnp", cm.OBJ_INNER)):
        assert np.array_equal(cm._points(*no_v2, c4, m)[1], obj)
    for m in ("hsv+chamfer", "hsv+nf-corner-outer", "hsv+nf-corner-inner", "hsv+partial", "hsv+bbox-only"):
        assert cm._points(*no_v2, c4, m) is None


def test_the_eight_slots_are_gate_corners_v2s():
    """The slot order and the object frame are the v2 detector's own (gate_corners_v2._obj_gate8), not this module's guess."""
    sys.path.insert(0, str(REPO / "flight_client"))
    try:
        import params
        params.override({"AIGP_DRONE": "gollum"}, "test_walk")
        gc2 = pytest.importorskip("gate_corners_v2")
    except Exception as e:
        pytest.skip(f"gate_corners_v2 not importable here: {e!r}")
    assert np.allclose(gc2._obj_gate8(2 * cm.GATE_INNER_HALF_M, 2 * cm.GATE_OUTER_HALF_M), cm.OBJ_SLOTS)


def test_range_is_trusted_less_than_bearing_and_worse_far_away():
    cam = camera()
    def sig(r):
        uv, _, t = _square_view(cam, r)
        s = cm.solve(cam, uv, cm.OBJ_OUTER, sigma_px=1.0, mid_plane=False)
        u = (s["pos_body"] - cam.offset_body) / r
        along = math.sqrt(u @ s["cov_body"] @ u)
        return along, math.sqrt(np.trace(s["cov_body"]) - along ** 2)
    a4, c4 = sig(4.0)
    a16, c16 = sig(16.0)
    assert a4 > c4 and a16 > c16
    assert a16 / a4 > 8.0                                # about r^2


def test_a_gate_from_both_sides_lands_in_one_place():
    """The printed faces are 10 cm apart, so face fixes from the two sides disagree by that; the mid-plane fix does not."""
    cam = camera()
    d = 6.0
    uv, _, _ = _square_view(cam, d - cm.GATE_DEPTH_HALF_M)
    a = cm.solve(cam, uv, cm.OBJ_OUTER, mid_plane=True)
    b = cm.solve(cam, uv, cm.OBJ_OUTER, mid_plane=False)
    assert abs((np.linalg.norm(a["pos_body"] - cam.offset_body)) - d) < 0.005
    assert abs((np.linalg.norm(a["pos_body"] - cam.offset_body) - np.linalg.norm(b["pos_body"] - cam.offset_body)) - cm.GATE_DEPTH_HALF_M) < 0.002


def test_the_flight_detector_gets_the_same_answer():
    """The same corners through flight_client/gate_detector, at the tap, as the worker builds it: position and normal agree."""
    fc = str(REPO / "flight_client")
    sys.path.insert(0, fc)
    try:
        import params
        params.override({"AIGP_DRONE": "gollum", "DET_CALIB_FRAME_W": float(TAP)}, "test_walk")
        gd = pytest.importorskip("gate_detector")
    except Exception as e:                              # a params key already read, or a module this interpreter cannot import
        pytest.skip(f"flight detector not importable here: {e!r}")
    assert abs(gd.GATE_HALF_SIZE_M - cm.GATE_OUTER_HALF_M) < 1e-9 and abs(gd.GATE_INNER_HALF_M - cm.GATE_INNER_HALF_M) < 1e-9
    import map_fusion
    assert map_fusion.GATE_DEPTH_HALF_M == cm.GATE_DEPTH_HALF_M
    cam = camera()
    assert abs(gd.FX - cam.fx) < 1e-6 and abs(gd.CY - cam.cy) < 1e-6
    assert np.allclose(np.ravel(gd.DIST_COEFFS), cam.dist)
    for d, az, off in ((4.0, 25.0, (0.2, 0.05)), (7.5, 15.0, (-0.25, 0.08)), (11.0, -20.0, (0.1, -0.06)), (15.0, 35.0, (-0.1, 0.02))):
        uv, _, _ = _square_view(cam, d, az, off, tip_deg=2.0)
        pose = gd.estimate_pose_solvepnp(uv)
        assert pose is not None and pose["reproj_error_px"] < 0.01, (d, az, pose and pose["reproj_error_px"])
        ours = cm.solve(cam, uv, cm.OBJ_OUTER, mid_plane=False, hint_normal_body=gd._camera_to_body(pose["normal_cam"]))
        assert np.linalg.norm(ours["pos_body"] - gd._camera_pos_to_body(pose["pos_cam"])) < 0.003
        assert np.degrees(np.arccos(min(1.0, abs(float(ours["normal_body"] @ gd._camera_to_body(pose["normal_cam"])))))) < 0.1


# ----------------------------------------------------------------------------------- the walk
def test_the_walk_maps_the_course_through_the_drones_camera(solved):
    fl, p, truth = solved
    # no stand heights given, so the map's heights are above the start: the truth's own start, 8.5 cm off its floor, is the zero
    f = fit(p, truth["gates"], z0=float(np.interp(p.t[0], truth["t"], truth["p"][:, 2])))
    print(f"\nwalk: {p.G} landmarks, plan rms {f['rms'] * 100:.1f} cm, scale {f['scale']:.4f}, heights {f['z_err'] * 100:.1f} cm, tilt {math.degrees(p.total_tilt):+.2f} deg, {fl.notes}")
    assert p.G == 11
    assert f["rms"] < 0.06
    assert abs(f["scale"] - 1.0) < 0.004
    assert f["z_err"] < 0.06


def test_the_mounts_tilt_is_measured(solved):
    _, p, _ = solved
    assert abs(p.total_tilt - TILT_ERROR) < math.radians(0.4)


def test_the_map_is_as_big_as_the_focal_length_says(walk, tmp_path):
    """The same walk's pixels through a focal length 2 % longer: every range reads 2 % long, sideways offsets do not move (x = u Z / f), and
    so the map grows by something between: 1.3 % on this course. It is not the IMU holding it back: weighting the IMU down changes nothing."""
    d, truth = walk
    c = json.loads(CALIB.read_text())
    c["camera_matrix"][0][0] *= 1.02
    c["camera_matrix"][1][1] *= 1.02
    f = tmp_path / "long.json"
    f.write_text(json.dumps(c))
    fl = gs.load_walk(d, camera=f)
    assert fl.notes["camera"]["sha256"] != fl.notes["camera"]["logged_sha256"]
    p = gs.run(fl, gs.walk_cfg())
    r = fit(p, truth["gates"])
    big = 1.0 / r["scale"]                               # the fit takes the solved map onto the truth
    print(f"\nf + 2 %: the map is {(big - 1.0) * 100:+.2f} % against the truth")
    assert 1.008 < big < 1.026


def test_the_raw_imu_beats_a_disarmed_fc_for_attitude(solved):
    """Footsteps lean a disarmed Betaflight's attitude; the offline filter on the raw IMU does not lean."""
    fl, _, truth = solved
    t = truth["t"]
    own_r = np.interp(t, fl.t_att, fl.roll)
    own_p = np.interp(t, fl.t_att, fl.pitch)
    e_own = np.degrees(np.sqrt(np.mean((own_r - truth["roll"]) ** 2 + (own_p - truth["pitch"]) ** 2)))
    e_fc = np.degrees(np.sqrt(np.mean((truth["fc_roll"] - truth["roll"]) ** 2 + (truth["fc_pitch"] - truth["pitch"]) ** 2)))
    print(f"\nattitude error rms: raw IMU {e_own:.3f} deg, disarmed FC {e_fc:.3f} deg")
    assert e_own < 0.6 * e_fc


def test_the_stops_are_found(solved):
    fl, _, _ = solved
    assert fl.notes["still_windows"] >= 15


def test_the_board_and_the_re_solve_agree(solved):
    fl, _, _ = solved
    a = fl.notes["agreement"]
    assert abs(a["range_frac"]) < 0.01


def test_the_jacobian_holds_with_a_walks_terms_on(walk):
    """The measured covariance and the zero-velocity rows differentiate as the code says."""
    d, _ = walk
    fl = gs.load_walk(d)
    cfg = gs.walk_cfg()
    p = gs.run(fl, cfg, passes=1, t_window=(fl.t_motion, fl.t_motion + 30.0))
    assert len(p.zi) > 0
    x = p.x + np.random.default_rng(1).normal(0, 1e-3, p.n)
    _, J = p.residuals(x, robust=False)
    rng = np.random.default_rng(2)
    for _k in range(5):
        v = rng.normal(0, 1.0, p.n)
        v /= np.linalg.norm(v)
        h = 1e-6
        rp, _ = p.residuals(x + h * v, jac=False, robust=False)
        rm, _ = p.residuals(x - h * v, jac=False, robust=False)
        assert np.linalg.norm((rp - rm) / (2 * h) - J @ v) < 1e-3 * max(np.linalg.norm(J @ v), 1.0)


def test_the_map_says_where_the_walk_went(solved):
    fl, p, _ = solved
    m = gs.to_map(p, "a walk")
    assert 100 < len(m["path_ned"]) <= 3000 and m["path_ned"][0] == pytest.approx(p.poses[0][0].round(3).tolist())
    assert len(m["stops_ned"]) == fl.notes["still_windows"]
    assert 50.0 < m["path_length_m"] < 300.0 and m["duration_s"] > 60.0


def test_the_map_page_fetches_nothing_and_the_data_cannot_break_out_of_it(solved):
    """It has to open at the course with no internet, and a run's path is free text."""
    import show_map
    m = gs.to_map(solved[1], "x</script><script>alert(1)</script>")
    html = show_map.page(json.loads(json.dumps(m)))
    assert "<script>alert" not in html and show_map.MARK not in html
    assert not re.search(r"""(?:\bsrc|\bhref)\s*=|@import|url\(""", html)
    block = html.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(block)["gates"] == json.loads(json.dumps(m["gates"]))


def test_a_singular_sigma_does_not_stop_the_page():
    """Python writes NaN into JSON and a browser's JSON.parse refuses the whole file."""
    import show_map
    gate = dict(landmark=0, opening_centre_ned=[1.0, 2.0, -1.4], through_axis_ned=[1.0, 0.0, 0.0], through_axis_yaw_deg=0.0, sigma_ned_m=[float("nan"), 0.1, 0.1], sigma_yaw_deg=float("inf"), crossings=1, sightings=40)
    block = show_map.page(dict(gates=[gate])).split('type="application/json">')[1].split("</script>")[0]
    got = json.loads(block, parse_constant=lambda c: pytest.fail(f"{c} reached the page"))
    assert got["gates"][0]["sigma_ned_m"][0] is None and got["gates"][0]["sigma_yaw_deg"] is None


def test_what_is_not_a_map_is_refused():
    import show_map
    with pytest.raises(ValueError, match="no list of gates"):
        show_map.page(dict(frame="x"))


def test_a_walk_that_saw_nothing_says_so(walk):
    fl = gs.load_walk(walk[0])
    with pytest.raises(gs.NothingToMap):
        gs.run(replace(fl, sightings=fl.sightings.iloc[0:0]), gs.walk_cfg())


def test_a_late_rows_redo_is_one_sighting_and_gsc_partials_are_not_fixes():
    m = pd.DataFrame({"t_cap": [1.0, 2.0, 1.0, 3.0], "status": ["matched", "matched", "redo:matched", "matched"], "gate": ["1", "2", "1", "3"],
                      "method": ["v2+pnp", "v2+pnp", "v2+pnp", "amodal+gsc+k2"], "range_m": [5.0, 6.0, 5.0, 7.0], "az_deg": [1.0, 2.0, 1.0, 3.0],
                      "el_deg": [0.1, 0.2, 0.1, 0.3]})
    out = gs._fixes(m)
    assert len(out) == 2 and set(out.gate) == {"1", "2"}
    assert (out.status == "matched").all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-s"]))


def test_the_open_walk_goes_round_every_gate():
    """synthetic_walk --pattern open: never through a gate's frame (2.7 m wide), never within 2 m of an opening's centre,
    and every gate stood before and behind on its own axis."""
    _, p, *_ = person_walk(0, 0.005, "open")
    for name, c, a in course():
        ax = a[:2] / np.linalg.norm(a[:2])
        rel = p[:, :2] - c[:2]
        d, lat = rel @ ax, np.abs(rel @ np.array([-ax[1], ax[0]]))
        assert not np.any((np.sign(d[:-1]) != np.sign(d[1:])) & (lat[:-1] < 1.35)), f"through gate {name}"
        assert np.min(np.linalg.norm(rel, axis=1)) > 2.0, f"too near gate {name}"
        if name != "9t":
            on_axis = lat < 0.05
            assert np.any(on_axis & (d < -3.5)) and np.any(on_axis & (d > 3.5)), f"gate {name} not stood before and behind"
