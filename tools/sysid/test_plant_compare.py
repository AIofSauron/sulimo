"""tools/sysid/plant_compare.py: the plant port against the C++, and the tool on a synthetic flight with known answers.

    python3 -s -m pytest tools/sysid/test_plant_compare.py -q
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import plant_compare as pc   # noqa: E402

G = pc.G


def test_rotor_port_matches_the_cpp():
    """native/sim/rotor.cpp's rotor_force (ct0 0.139, cp0 0.0666, rho 1.18) compiled and run: thrust and torque to 9 digits."""
    cpp = {(400, 0): (1.133318212, 0.017561238), (400, 5): (0.545741975, 0.014532977), (400, -1): (1.207986763, 0.017431094),
           (777, 0): (4.276356694, 0.066263930), (777, 5): (3.414583647, 0.066901134), (777, -1): (4.421400354, 0.066011124),
           (900, 0): (5.737423451, 0.088903768), (900, 5): (4.794807084, 0.090313868), (900, -1): (5.905427690, 0.088610943)}
    P = pc.Plant(dict(ct0=0.139, cp0=0.0666))
    for (om, va), (t, q) in cpp.items():
        tt, qq = P.rotor(om, va)
        assert abs(float(tt) - t) < 2e-9 and abs(float(qq) - q) < 2e-9


def test_hover_duty_holds_the_weight():
    P = pc.Plant(pc.read_plant_file(pc.DEFAULT_PLANT))
    d = P.hover_duty(23.2)
    f = P.specific_force(np.array([d]), np.array([23.2]), np.zeros((1, 3)))[0]
    assert abs(-f[0, 2] - G) < 0.02 * G


def _synthetic_run(root, drag, k_thrust, seed=0):
    """A 70 s flight: speed up to 9 m/s with braking, tilt to 25 deg, the plant's own motion at `drag` and thrust x k."""
    rng = np.random.default_rng(seed)
    plant = pc.Plant(dict(pc.read_plant_file(pc.DEFAULT_PLANT), drag_dx=drag, drag_dy=drag))
    fc = pc.FcChain("gollum")
    t = np.arange(0.0, 70.0, 0.01)
    speed = 4.5 - 4.5 * np.cos(2 * np.pi * t / 35.0)                   # 0 .. 9 m/s twice, braking each time
    pitch = np.radians(-0.8 * np.degrees(np.arctan(np.gradient(speed, t) / G)) * 2.0)
    pitch = np.clip(pitch, -0.45, 0.45)
    roll = 0.12 * np.sin(2 * np.pi * t / 7.0)
    yaw = np.zeros_like(t)
    v = np.column_stack([speed, 0.3 * np.sin(t / 3.0), 0.0 * t])
    R = pc.rot(roll, pitch, yaw)
    vb = np.einsum("nji,nj->ni", R, v)
    u = 0.23 + 0.04 * np.sin(2 * np.pi * t / 11.0)
    V = np.linspace(24.0, 22.0, len(t))
    f, _ = plant.specific_force(fc.duty_of(u), V, vb)
    f[:, 2] *= k_thrust
    f += rng.normal(0, 0.03, f.shape)
    run = os.path.join(root, "synth")
    c = os.path.join(run, "csv")
    os.makedirs(c)
    ts = t + 100.0
    board = np.column_stack([f[:, 0], -f[:, 1], -f[:, 2]]) / G * 512.0
    pd.DataFrame(dict(t_mono_s=ts, ax=board[:, 0], ay=board[:, 1], az=board[:, 2], gx=0, gy=0, gz=0)).to_csv(os.path.join(c, "fc_imu.csv"), index=False)
    # sticks: random steps; the FC's attitude is the loop's response (0.08 s dead, 0.16 s lag)
    sr = np.repeat(rng.uniform(-0.15, 0.15, len(t) // 100 + 1), 100)[:len(t)]
    sp = np.repeat(rng.uniform(-0.15, 0.15, len(t) // 100 + 1), 100)[:len(t)]
    def loop(s):
        d = np.concatenate([np.zeros(8), s[:-8]])
        out = np.zeros(len(s)); a = 0.01 / 0.17
        for i in range(1, len(s)):
            out[i] = out[i - 1] + a * (d[i] * fc.level_limit - out[i - 1])
        return out
    pd.DataFrame(dict(t_mono_s=ts, roll_deg=loop(sr), pitch_deg=loop(sp), yaw_deg=0.0)).to_csv(os.path.join(c, "fc_attitude.csv"), index=False)
    pd.DataFrame(dict(t_mono_s=ts, stick_r=sr, stick_p=sp, stick_y=0.0, throttle=u, override=1.0)).to_csv(os.path.join(c, "cmd.csv"), index=False)
    pd.DataFrame(dict(t_mono_s=ts, px=0.0, py=0.0, pz=-2.0, vx=v[:, 0], vy=v[:, 1], vz=v[:, 2], roll_deg=np.degrees(roll),
                      pitch_deg=np.degrees(pitch), yaw_deg=0.0, sig_p=0.1)).to_csv(os.path.join(c, "est.csv"), index=False)
    tb = ts[::10]
    pd.DataFrame(dict(t_mono_s=tb, voltage_v=V[::10], amps=15.0 + 10.0 * np.sin(tb / 3.0))).to_csv(os.path.join(c, "fc_battery.csv"), index=False)
    pd.DataFrame(dict(t_mono_s=ts[::10], armed=1, mode_flags=2)).to_csv(os.path.join(c, "fc_status.csv"), index=False)
    json.dump({"drone": "gollum"}, open(os.path.join(run, "bundle.json"), "w"))
    return run


def test_the_drone_is_never_guessed(tmp_path):
    """D4: a ROS 2 run's meta.json has no args; a new drone's run was read with Gollum's FC dump without a word"""
    run = tmp_path / "0210_auto"
    run.mkdir()
    (run / "meta.json").write_text('{"argv": [], "bundle": "bundle.json"}')
    with pytest.raises(SystemExit, match="--drone NAME"):
        pc.drone_of(str(run))
    (run / "bundle.json").write_text('{"drone": "pippin"}')
    assert pc.drone_of(str(run)) == "pippin"
    by_path = tmp_path / "gimli" / "0211_manual"
    by_path.mkdir(parents=True)
    assert pc.drone_of(str(by_path)) == "gimli"


def test_runs_of_two_drones_are_not_pooled(tmp_path):
    a, b = (_synthetic_run(str(tmp_path / d), drag=0.255, k_thrust=1.0) for d in ("a", "b"))
    json.dump({"drone": "gimli"}, open(os.path.join(b, "bundle.json"), "w"))
    with pytest.raises(SystemExit, match="different drones"):
        pc.main([a, b, "--no-plot"])


def test_recovers_drag_thrust_and_says_what_is_missing(tmp_path, capsys):
    plant_file = pc.DEFAULT_PLANT
    before = hashlib.sha256(open(plant_file, "rb").read()).hexdigest()
    run = _synthetic_run(str(tmp_path), drag=0.36, k_thrust=1.10)
    out = tmp_path / "out"
    rc = pc.main([run, "--out", str(out), "--no-plot", "--target-speed", "12", "--hard-accel", "0.5", "--json", str(tmp_path / "r.json")])
    assert rc == 0
    txt = capsys.readouterr().out
    A = json.load(open(tmp_path / "r.json"))[0]
    assert abs(A["thrust"]["k"] - 1.10) < 0.03
    assert A["drag"]["thr_used"] == 6.0                                  # enough data above 6 m/s
    # the rotor ratio the tool measures is sqrt(f_z/g) (k 1.1 makes it 5 % high), so the drag reads 5 % low
    assert abs(A["drag"]["c_hi"] - 0.36 / math.sqrt(1.10)) < 0.03
    assert "OFF" in txt and "MISSING" in txt and "no data above" in txt   # target 12 m/s: the 9 m/s peak falls short
    assert A["cov"]["segments"]["brake"]["n"] >= 1
    assert os.path.exists(out / "summary.txt")
    assert hashlib.sha256(open(plant_file, "rb").read()).hexdigest() == before      # read-only


def test_matching_plant_is_ok(tmp_path, capsys):
    run = _synthetic_run(str(tmp_path), drag=0.255, k_thrust=1.0)
    pc.main([run, "--no-plot"])
    txt = capsys.readouterr().out
    line = [ln for ln in txt.splitlines() if ln.strip().startswith("thrust scale")][0]
    assert "[ok" in line
    dl = [ln for ln in txt.splitlines() if ln.strip().startswith("drag d")][0]
    assert "OFF" not in dl


def test_a_piloted_run_with_a_vision_track(tmp_path, capsys):
    """a piloted (sysid_logger) run: no est.csv, its fc_status flight_mode_flags; the velocity from a track
    (tools/sysid/piloted_velocity.py's columns) given by --track. The fix-age gate: a track whose samples are all far from a gate fix
    gives no trusted velocity at all (the IMU's own integral is never read as a measurement)."""
    run = _synthetic_run(str(tmp_path), drag=0.36, k_thrust=1.10)
    c = os.path.join(run, "csv")
    e = pd.read_csv(os.path.join(c, "est.csv"))
    os.remove(os.path.join(c, "est.csv"))
    st = pd.read_csv(os.path.join(c, "fc_status.csv")).rename(columns={"mode_flags": "flight_mode_flags"})
    st.to_csv(os.path.join(c, "fc_status.csv"), index=False)
    tr = pd.DataFrame(dict(t_mono_s=e["t_mono_s"], p_n=e["px"], p_e=e["py"], p_d=e["pz"], v_n=e["vx"], v_e=e["vy"], v_d=e["vz"],
                           roll_deg=e["roll_deg"], pitch_deg=e["pitch_deg"], yaw_deg=e["yaw_deg"], sig_p=0.1, sig_v=0.05, armed=1,
                           fix_age_s=0.1, fixes_1s=20))
    good = tmp_path / "good.csv"
    tr.to_csv(good, index=False)
    j = tmp_path / "r.json"
    assert pc.main([run, "--track", str(good), "--no-plot", "--hard-accel", "0.5", "--json", str(j)]) == 0
    A = json.load(open(j))[0]
    out = capsys.readouterr().out
    assert "vision replay track" in out and "trusted within 0.5 s of a gate fix" in out
    assert abs(A["drag"]["c_hi"] - 0.36 / math.sqrt(1.10)) < 0.03          # the same answer as from the board's est.csv
    r = pc.load_run(run, str(tmp_path))
    assert r["armed"]["mode"] is not None and pc.mode_of(r, "auto") == "angle"     # sysid_logger's flight_mode_flags is read
    tr["fix_age_s"] = 2.0
    stale = tmp_path / "stale.csv"
    tr.to_csv(stale, index=False)
    assert pc.main([run, "--track", str(stale), "--no-plot", "--json", str(j)]) == 0
    assert "no trusted velocity" in capsys.readouterr().out
