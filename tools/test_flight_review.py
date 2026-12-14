#!/usr/bin/env python3
"""The flight review tools (`tools/flight_run.py`, `tools/video/flight_detections.py`, `tools/traj/plot_flight.py`): the geometry
that puts a logged sighting back on its picture, the picture each row belongs to, and which run a name means.

    python -m pytest tools/test_flight_review.py -q

Covers: mapgate's range / az / el (native/eskf/fusion_host.cpp) inverted to pos_body exactly, in front of and behind the camera;
the gate drawn through the bundle's lens equals tools/replay/v3_works_bar.py project8's (the look's and the works bar's drawing);
the 960 tap -> 640 pixel map is cv2.resize's pixel-centre rule; the capture offset is measured on the log and each row finds its
picture; DRONE/NNNN prefers the _auto folder, DRONE/latest[:N] takes the newest auto runs with csv/; a run's course, table, tilt,
phases and drone are read from its own files.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(HERE, "video"), os.path.join(HERE, "replay")):
    sys.path.insert(0, p)
import flight_detections as fd  # noqa: E402
import flight_run  # noqa: E402
import v3_works_bar as wb  # noqa: E402

K = np.array([[638.14706489713, 0.0, 475.6141292175388], [0.0, 635.294923677208, 264.5129354453905], [0.0, 0.0, 1.0]])
DIST = np.array([0.0705005996166702, -0.2054900500531915, 0.0006598714879145328, -0.004502969624450264, 0.19564325127537188])
OFF = np.array([0.13335, 0.01905, 0.0])


def test_pos_body_inverts_fusion_host():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p = rng.uniform(-20, 20, 3)
        if abs(p[0]) < 0.05:
            continue
        r = float(np.linalg.norm(p))
        az, el = math.degrees(math.atan2(p[1], p[0])), math.degrees(math.atan2(p[2], p[0]))
        assert np.allclose(fd.pos_body(r, az, el), p, atol=1e-9)


def test_gate_matches_project8():
    tilt = 15.76
    cam = fd.Cam(K, DIST, fd.cam_B(math.radians(tilt)), OFF)
    roll, pitch = math.radians(3.0), math.radians(-12.0)
    down = wb.rwb(roll, pitch, 0.0).T @ np.array([0.0, 0.0, 1.0])
    for p_body, n_body in (([7.5, 0.3, -1.2], [-0.99, 0.05, 0.1]), ([4.0, -1.5, 0.4], [-0.9, 0.4, 0.0])):
        p_body, n_body = np.array(p_body), np.array(n_body) / np.linalg.norm(n_body)
        ref = np.array(wb.project8(p_body, n_body, down, K, DIST, cam.B, OFF)).reshape(2, 4, 2)
        c = cam.to_cam(p_body)
        inner, outer = cam.squares(c, cam.B.T @ n_body, cam.B.T @ -down)
        for mine, theirs in ((inner, ref[0]), (outer, ref[1])):
            a = np.array(sorted(map(tuple, np.round(mine, 6))))
            b = np.array(sorted(map(tuple, np.round(fd.tap_to_640(theirs), 6))))
            assert np.allclose(a, b, atol=1e-4)


def test_tap_to_640_is_the_resize_rule():
    # 1920 px u -> 640: (u + 0.5) / 3 - 0.5; 960 tap u -> 1920: 2u + 0.5
    assert np.allclose(fd.tap_to_640([[0.0, 0.0]]), [[(0.5 + 0.5) / 3 - 0.5] * 2])
    assert np.allclose(fd.tap_to_640([[959.5, 539.5]]), [[639.5, 359.5]])


def test_capture_offset_and_frames():
    n = 300
    cap_t = 100.0 + np.arange(n) / 30.0 + np.random.default_rng(1).normal(0, 0.0005, n)
    cf = pd.DataFrame(dict(frame=np.arange(1, n + 1), t_mono_s=cap_t + 0.022))
    pick = np.array([5, 6, 6, 40, 200, 299])
    mg = pd.DataFrame(dict(t_cap=cap_t[pick - 1]))
    frames, off, frame_t = fd.capture_frames(cf, mg)
    assert abs(off - 0.022) < 1e-9
    assert list(frames) == list(pick)
    assert abs(frame_t[40] - cap_t[39]) < 1e-9


def _run(root, drone, name, csv=True):
    d = os.path.join(root, drone, name)
    os.makedirs(os.path.join(d, "csv") if csv else d)
    return d


def test_find_all(tmp_path):
    root = str(tmp_path)
    for name, csv in (("0012_auto", True), ("0013_auto", True), ("0013_manual", True), ("0014_auto", False), ("0015_auto", True)):
        _run(root, "legolas", name, csv)
    f = lambda *s: [os.path.basename(x) for x in flight_run.find_all(list(s), root)]
    assert f("legolas/13") == ["0013_auto"]
    assert f("legolas/0013_manual") == ["0013_manual"]
    assert f("legolas/latest") == ["0015_auto"]
    assert f("legolas/latest:3") == ["0012_auto", "0013_auto", "0015_auto"]       # 0014 has no csv/
    d = os.path.join(root, "legolas", "0012_auto")
    assert flight_run.find_all([d], root) == [os.path.abspath(d)]


def test_load_reads_the_run(tmp_path):
    d = _run(str(tmp_path), "legolas", "0015_auto")
    rows = [(10.0, "phase", "PREFLIGHT"), (20.0, "phase", "TAKEOFF"), (21.0, "camera_pitch",
            "OK: +0.76 deg on the file's +15.00 -> +15.76 deg, IQR 0.02 deg over 15 frames of gate 1 at 7.5 m"),
            (27.0, "phase", "COURSE"), (27.0, "info", "course: se3 on /home/jetson/courses/pq1_walked_frodo_0212/"
            "traj_pq1_walked_frodo_0212_yaw_tilt00_lap60.csv: 55.12 s, 292.5 m from N 0.00 E 0.00 z_up 1.39; state prediction 30 ms"),
            (12.0, "check", "PASS geofence: the course's box: N -23.2..26.6 m, E -3.0..21.5 m, 5.14 m up (the path)"),
            (83.0, "phase", "LAND  (stop reached at s 292.5 m)"), (90.0, "phase", "SETTLE  (touchdown)")]
    pd.DataFrame([dict(timestamp_ns=int(t * 1e9), t_mono_s=t, sequence=i, kind=k, detail=x) for i, (t, k, x) in enumerate(rows)]) \
        .to_csv(os.path.join(d, "csv", "event.csv"), index=False)
    json.dump({"argv": ["--drone", "gimli", "--profile", "course", "--drone", "legolas"]}, open(os.path.join(d, "meta.json"), "w"))
    json.dump({"vision": {"detector": {"camera_tilt_rad": math.radians(15.0)}}}, open(os.path.join(d, "bundle.json"), "w"))
    R = flight_run.load(d)
    assert R["drone"] == "legolas" and R["number"] == "0015" and R["label"] == "legolas 0015 lap60"
    assert R["course"] == "pq1_walked_frodo_0212" and R["table"] == "traj_pq1_walked_frodo_0212_yaw_tilt00_lap60.csv"
    assert (R["se3_s"], R["se3_m"]) == (55.12, 292.5)
    assert abs(R["tilt_deg"] - 15.76) < 1e-9 and abs(R["tilt_file_deg"] - 15.0) < 1e-9
    assert (R["t_takeoff"], R["t_course"], R["t_land"], R["t_end"]) == (20.0, 27.0, 83.0, 90.0)
    assert R["fence"] == [-23.2, 26.6, -3.0, 21.5, 5.14]
    assert os.path.isfile(R["table_path"])                     # the venue course's lap60 table is in this checkout


def test_course_map_of_every_course():
    """the map is the file course.json names, not always courses/NAME/course_map.json (PQ1's is in flight_client/)"""
    root = os.path.join(flight_run.REPO, "courses")
    names = [n for n in sorted(os.listdir(root)) if os.path.isfile(os.path.join(root, n, "course.json"))]
    assert "pq1" in names
    for name in names:
        with open(os.path.join(root, name, "course.json"), encoding="utf-8") as f:
            want = json.load(f)["openings"]
        got = flight_run.course_map(name)
        assert sorted(got) == sorted(str(x) for x in want), name
        assert all(len(centre) == 3 and len(axis) == 3 for centre, axis in got.values()), name


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
