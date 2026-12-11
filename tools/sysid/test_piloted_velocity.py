"""tools/sysid/piloted_velocity.py's pure parts: the clock match, the track's fix age, the coverage numbers, the run file.

    python3 -s -m pytest tools/sysid/test_piloted_velocity.py -q
"""
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import piloted_velocity as pv   # noqa: E402


def _imu(n, t0, layout):
    out = []
    for i in range(n):
        c = (i % 7 - 3, (i * 5) % 11 - 5, 512 + i % 3, (i * 3) % 13, -(i % 5), i % 2)
        if layout == "sysid":
            out.append((t0 + 0.02 * i, dict(seq=i, rtt_ms=3.0, acc_x=c[0], acc_y=c[1], acc_z=c[2], gyro_x=c[3], gyro_y=c[4], gyro_z=c[5])))
        else:
            out.append((t0 + 0.02 * i, dict(t_sent=0.0, ax=c[0], ay=c[1], az=c[2], gx=c[3], gy=c[4], gz=c[5])))
    return out


def test_clock_offset_matches_the_replayed_imu():
    rec = _imu(600, 500.0, "sysid")                              # the recording (sysid_logger's fields)
    rep = [(t - 500.0 + 80.0 + 0.0, v) for t, v in _imu(600, 500.0, "stack")][100:450]    # the replay, from sample 100 on
    assert abs(pv.clock_offset(rec, rep) - (80.0 - 500.0)) < 1e-9
    bad = [(t + (0.01 if i > 200 else 0.0), v) for i, (t, v) in enumerate(rep)]
    with pytest.raises(ValueError):
        pv.clock_offset(rec, bad)                                # not one offset: refused
    with pytest.raises(ValueError):
        pv.clock_offset(rec, rep[:10])


def test_track_fix_age_and_trust():
    est = [(t, dict(px=0.0, py=0.0, pz=-1.0, vx=3.0, vy=4.0, vz=0.0, roll_deg=0.0, pitch_deg=-10.0, yaw_deg=0.0, sig_p=0.2, sig_v=0.1,
                    armed=1)) for t in (10.0, 10.5, 11.0, 12.5)]
    mg = [(0.0, dict(t_cap=10.4, accepted=1, bearing=0)), (0.0, dict(t_cap=10.45, accepted=1, bearing=1)),
          (0.0, dict(t_cap=10.9, accepted=0, bearing=0)), (0.0, dict(t_cap=10.4, accepted=1, bearing=0))]
    fx = pv.accepted_fixes(mg)
    assert fx == [10.4]                                          # bearing-only and rejected rows fix nothing; each capture once
    rows = pv.build_track(est, fx, offset=-90.0)
    assert [r["t_mono_s"] for r in rows] == [100.0, 100.5, 101.0, 102.5]
    assert rows[0]["fix_age_s"] is None and abs(rows[1]["fix_age_s"] - 0.1) < 1e-9 and rows[1]["fixes_1s"] == 1
    s = pv.summary(rows, [(100.0, 103.0)], max_fix_age=0.5, sigma_max=0.5, fixes_rec=[100.4])
    assert s["trusted"] == 1 and s["samples"] == 4 and abs(s["speed_max"] - 5.0) < 1e-9 and s["fixes"] == 1
    assert abs(s["longest_gap_s"] - 2.6) < 1e-9
    assert "trusted (within 0.5 s of a fix" in pv.summary_text(s, 0.5, 0.5)


def test_armed_windows():
    st = [(1.0, dict(armed=0)), (2.0, dict(armed=1)), (5.0, dict(armed=1)), (6.0, dict(armed=0)), (7.0, dict(armed=1)), (8.0, dict(armed=1))]
    assert pv.armed_windows(st) == [(2.0, 6.0), (7.0, 8.0)]


def test_run_file_text():
    t = pv.run_file_text("gollum", "course", "/r")
    assert t.splitlines()[1:] == ["drone: gollum", "profile: course", "console: all", "runs_dir: /r"]
    t = pv.run_file_text("gollum", "course", "/r", ros_domain=7, tilt=0.0)
    assert "camera_tilt_planned_deg: 0 " in t and "traj_loop21_yaw_tilt00.csv" in t and "  DET_CAMERA_TILT_DEG: 0 " in t
    assert "ros:\n  domain_id: 7" in t
    with pytest.raises(Exception):
        pv.run_file_text("gollum", "course", "/r", tilt=7.0)    # no heading table for 7 deg: refused, not rounded


def test_the_drone_is_the_recordings_not_the_host_name(tmp_path):
    assert pv.drone_of(str(tmp_path), "bilbo") == "bilbo"
    with pytest.raises(SystemExit):
        pv.drone_of(str(tmp_path), None)
    m = tmp_path / "meta.yaml"
    m.write_text("run: {host: ubuntu}\n")
    assert pv.drone_of(str(tmp_path), None) == "ubuntu"
    m.write_text("run: {host: ubuntu}\nrecording: {drone: {board: null, run_file: gollum}}\n")
    assert pv.drone_of(str(tmp_path), None) == "gollum"
    m.write_text("run: {host: ubuntu}\nrecording: {drone: {board: gimli, run_file: gollum}}\n")
    assert pv.drone_of(str(tmp_path), None) == "gimli"
    assert "fc_dump: 2026-12-01_x" in pv.run_file_text("gimli", "course", "/r", fc_dump="2026-12-01_x").splitlines()


def test_write_track_columns(tmp_path):
    rows = pv.build_track([(1.0, dict(px=1, py=2, pz=-3, vx=0.5, vy=0, vz=0, roll_deg=0, pitch_deg=0, yaw_deg=90, sig_p=0.3, sig_v=0.1,
                                      armed=0))], [], 0.0)
    p = tmp_path / "t.csv"
    pv.write_track(str(p), rows)
    lines = p.read_text().splitlines()
    assert lines[0].split(",") == list(pv.TRACK_COLS)
    assert lines[1].split(",")[13] == ""                         # no fix yet: an empty fix age, never a made-up one
    assert not math.isnan(float(lines[1].split(",")[4]))
