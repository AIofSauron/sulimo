"""tools/sysid/fit_thrust_chain.py: the thrust exponent through Betaflight 4.4.3's throttle path.

    python3 -s -m pytest tools/sysid/test_fit_thrust_chain.py -q

The fit flown on the plant itself (tools/sysid/plant.py, the nominal set) the way the logs were flown -- a pilot's
throttle about the hover, the IMU through the FC's 10 Hz accelerometer filter at 57 Hz, the throttle at 25 Hz -- where
the answer is known; then on Gollum's own piloted flights where this machine has them (skipped otherwise).
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "tools", "ros2"), os.path.join(REPO, "onboard")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit_thrust_chain as T   # noqa: E402

G = 9.80665
PT3_CORR = 1.961459177
PILOT_RUNS = (("AIGP-Physical-Qualifier/Logs/gollum", "0077_manual_flight"),
              ("AIGP-Physical-Qualifier/Logs/gollum", "0078_manual_flight_2"),
              ("flightlogs/gollum", "0081_manual_exp3ms_att25_imu25_rc25"),
              ("flightlogs/gollum", "0082_manual_exp3ms_att20_imu50_rc25"),
              ("flightlogs/gollum", "0083_manual_exp5ms_att25_imu25_rc25"),
              ("flightlogs/gollum", "0084_manual_exp4ms_att25_imu25_rc25"),
              ("flightlogs/gollum", "0085_manual_exp3ms_att15_imu65_rc25"),
              ("flightlogs/gollum", "0086_manual_exp3ms_att25_imu25_rc25"))


def _plant(n, dz, r_int):
    import bundle
    import params
    import plant as pm
    a = SimpleNamespace(drone="gollum", fc_dump=None, pid_profile=2, hover_throttle=0.215, hover_v_ref=23.2, hover_v_exp=1.0,
                        cells=6, thrust_map_exp=2.0, sim_plant="nominal", sim_drag=None)
    b = bundle._plant(a, params)
    return pm.QuadPlant(dict(b["airframe"], thrust_exp=n, drag_dz=dz, r_int=r_int), b["fc"])


def _fly(n, dz, r_int, seed, gust=0.0, mode="pilot", seconds=60.0):
    """A flight of the plant at 1.5 m: `pilot` a random throttle (N(0, 0.011) held 0.2-1.0 s, smoothed) on a slow height
    hold through 0.3 s of the pilot's latency; `auto` the hover law (u_h sqrt(1 + a / g), a PID on a noisy height at
    50 Hz). The throttle through the FC's RC smoothing (a PT3 at 10 Hz) into the plant; a vertical gust (an OU force,
    `gust` m/s^2, 0.5 s). The run dict fit_thrust_chain.load() makes."""
    rng = np.random.default_rng(seed)
    P = _plant(n, dz, r_int)
    dt = 0.001
    P.reset((0.0, 0.0, -1.5), 0.0, motors_at_hover=True, volts=23.9)
    u_h = 0.215 * 23.2 / 23.9
    k3 = dt / (1.0 / (2.0 * PT3_CORR * math.pi * 10.0) + dt)
    s1 = s2 = s3 = u_h
    w = math.tan(math.pi * 10.0 / 1000.0)                      # the accelerometer's 10 Hz Butterworth biquad
    kb = 1.0 / (1.0 + math.sqrt(2.0) * w + w * w)
    b0, a1, a2 = w * w * kb, 2.0 * (w * w - 1.0) * kb, (1.0 - math.sqrt(2.0) * w + w * w) * kb
    x1 = x2 = y1 = y2 = 1.0
    gz = target = exc = zi = est = 0.0
    t_next = t_imu = t_rc = t_law = 0.0
    u_cmd = u_h
    hz, hv = [], []
    T_, F, Z, VZ, TU, U = [], [], [], [], [], []
    for i in range(int(seconds / dt)):
        t = i * dt
        z, vz = -P.p[2], -P.v[2]
        hz.append(z)
        hv.append(vz)
        if mode == "pilot":
            if t >= t_next:
                target, t_next = rng.normal(0.0, 0.011), t + rng.uniform(0.2, 1.0)
            exc += (target - exc) * dt / 0.08
            j = max(0, len(hz) - 300)
            u_cmd = u_h + exc + 0.03 * (1.5 - hz[j]) - 0.04 * hv[j]
        elif t >= t_law:
            t_law += 0.02
            est += -est * 0.02 + rng.normal(0.0, 0.05 * math.sqrt(0.04))
            e = 1.5 - (z + est)
            zi += e * 0.02
            u_cmd = u_h * math.sqrt(max(0.3, 1.0 + (2.25 * e - 2.4 * (vz + rng.normal(0.0, 0.05)) + 0.3 * zi) / G))
        u_q = round(1000.0 * min(max(u_cmd, 0.0), 1.0)) / 1000.0
        if t >= t_rc:
            t_rc += 0.04
            TU.append(t)
            U.append(u_q)
        s1 += (u_q - s1) * k3
        s2 += (s1 - s2) * k3
        s3 += (s2 - s3) * k3
        gz += -gz * dt / 0.5 + gust * math.sqrt(2.0 * dt / 0.5) * rng.normal()
        P.step(dt, 0.0, 0.0, 0.0, s3, True, (0.0, 0.0, gz))
        R, a = P.R(), P.a
        f_up = -(R[0][2] * a[0] + R[1][2] * a[1] + R[2][2] * (a[2] - G)) / G
        y = b0 * f_up + 2.0 * b0 * x1 + b0 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, f_up, y1, y
        if t >= t_imu:
            t_imu += 1.0 / 57.0
            T_.append(t)
            F.append(y + rng.normal(0.0, 0.02))
            Z.append(z)
            VZ.append(vz)
    t, f = np.array(T_), np.array(F)
    r = dict(name=f"sim_{mode}_{seed}", drone="gollum", t=t, f=f, imu_hz=57.0, V=None, h=None, ut=np.array(TU),
             u=np.array(U), spans=[(2.0, seconds - 0.5)], kind=mode)
    if mode == "pilot":
        r["vup_imu"] = (t, T.vup_from_imu(t, f, dict(t_mono_s=t, roll_deg=np.zeros(len(t)), pitch_deg=np.zeros(len(t)))))
    else:
        r["h"] = (t, np.array(Z), np.array(VZ) + rng.normal(0.0, 0.05, len(VZ)))
    return r


def _chain():
    """Gollum's newest dump, the throttle boost off (the plant does not model it; the harness's smoothing is the
    FC's)."""
    return T.chain_parts(dict(T.dump_fc(T.newest_dump("gollum")), boost=0.0))


def _fits(runs):
    ch = _chain()
    return [T.best_run(r, ch, None, "body", (10.0,)) for r in runs]


def test_the_throttle_path_in_two_halves_is_the_plants_and_both_drones_alike():
    """rcCommand's throttle c(u) and the collective o(c) compose to plant.QuadPlant.motor_output (chain_parts raises
    past 1e-4); the stack's hover throttle 0.215 is c 0.304 and o 0.320 (gollum.yaml); Frodo's newest dump makes the
    same path to 0 and carries the same RC smoothing (10 Hz) and throttle boost (0.5 at 15 Hz). Frodo's dumps live in
    the PQ1 archive beside this repo; the comparison is skipped without them."""
    g = T.chain_parts(T.dump_fc(T.newest_dump("gollum")))
    i = 215
    assert abs(g["c"][i] - 0.304) < 1e-3 and abs(g["full"][i] - 0.3204) < 1e-3, (g["c"][i], g["full"][i])
    fd = T.newest_dump("frodo")
    if fd is None:
        pytest.skip("no Frodo dump on this machine (AIGP-Physical-Qualifier/onboard/fc_config/frodo)")
    f = T.chain_parts(T.dump_fc(fd))
    assert float(np.max(np.abs(g["full"] - f["full"]))) == 0.0
    assert (g["rc_smooth_hz"], g["boost"], g["boost_hz"]) == (f["rc_smooth_hz"], f["boost"], f["boost_hz"]) == (10.0, 0.5, 15.0)


def test_the_fit_returns_the_plants_exponent_with_no_sag_and_no_gust():
    """The plant at n 1.9, drag_dz 0.4, r_int 0 (the voltage holds), no gust: three piloted flights pooled give
    1.9 +- 0.06 (measured on this harness 1.92, sd 0.03 a flight) and drag_dz 0.4 +- 0.15."""
    fits = _fits([_fly(1.9, 0.4, 0.0, s) for s in range(3)])
    n, dz, _ = T.pooled([b["b"] for b in fits], None)
    assert abs(n - 1.9) < 0.06, f"pooled n {n:.3f} (per flight {[round(b['n'], 3) for b in fits]}), the plant's 1.9"
    assert abs(dz - 0.4) < 0.15, f"pooled drag_dz {dz:.3f}, the plant's 0.4"


def test_the_packs_fast_sag_reads_the_exponent_low_by_a_fifth():
    """The same flights at the nominal pack (r_int 0.061, current ~ thrust^1.5) and the plant at n 2.0 with the gust
    that matches the logs' residual (0.2 m/s^2: rms 0.021 against the eight flights' 0.016-0.029): pooled 1.78
    (eight flights on this harness: 1.776-1.784), so 0.18-0.26 under the plant's own -- the shift the plant's
    nominal 2.0 is chosen to absorb (gollum.yaml fit.thrust_chain)."""
    fits = _fits([_fly(2.0, 0.4, 0.061, s, gust=0.2) for s in range(3)])
    n, _, _ = T.pooled([b["b"] for b in fits], None)
    assert 0.16 < 2.0 - n < 0.28, f"pooled n {n:.3f} at the plant's 2.0 (expected ~1.78)"


def test_the_hover_law_closes_the_loop_and_reads_far_lower():
    """The board's hover law on the same plant (n 2.0, the nominal pack, the gust 0.2): +-1-2 % of throttle against
    the noise of its own height estimate, the slope pulled toward 0 -- under 1.6 a flight (the 46 autonomous Gollum
    runs pooled: 1.25), what makes the autonomous runs unable to set n."""
    fits = _fits([_fly(2.0, 0.4, 0.061, s, gust=0.2, mode="auto") for s in range(2)])
    ns = [b["n"] for b in fits]
    assert max(ns) < 1.6, f"the hover law's flights read n {np.round(ns, 3)}, the plant's 2.0"


def test_gollums_piloted_flights_give_the_apparent_exponent(tmp_path):
    """The eight piloted Gollum flights of 2026-09-18 (acc_lpf_hz 10): pooled n 1.790 (run bootstrap 1.77-1.84),
    drag_dz 0.24 (0.21-0.30) -- what gollum.yaml fit.thrust_chain records. Skipped without the logs."""
    base = os.path.dirname(REPO)
    runs = [os.path.join(base, d, n) for d, n in PILOT_RUNS]
    if not all(os.path.isdir(p) for p in runs):
        pytest.skip("the eight piloted Gollum flights are not on this machine")
    ex = str(tmp_path)    # where 0081-0086 (flight.aigplog only) export to
    rs = [T.load(p, ex) for p in runs]
    ch = T.chain_parts(T.dump_fc(T.newest_dump("gollum")))
    fits = [T.best_run(r, ch, None, "body", T.acc_of("gollum", r["name"])) for r in rs]
    n, dz, _ = T.pooled([b["b"] for b in fits], None)
    assert abs(n - 1.790) < 0.02, f"pooled n {n:.3f}, recorded 1.790"
    assert abs(dz - 0.238) < 0.03, f"pooled drag_dz {dz:.3f}, recorded 0.238"
