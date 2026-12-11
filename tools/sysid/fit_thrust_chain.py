#!/usr/bin/env python3
"""The motor's thrust exponent and the voltage's, fitted through Betaflight 4.4.3's whole throttle path.

    python tools/sysid/fit_thrust_chain.py [RUN_DIR ...] [--out DIR] [--boot N] [--export-dir DIR]

RUN_DIR: a PQ1 run folder (csv/ in export_aigplog.py's layout, or a flight.aigplog this exports into --export-dir
first); default every Gollum and Frodo run under ../AIGP-Physical-Qualifier/Logs/{gollum,frodo} and
../flightlogs/{gollum,frodo} that flew (the Logs copy wins). Writes DIR/thrust_chain_fit.json, prints the report.

The model (the plant's, tools/sysid/plant.py QuadPlant._fc, native/sim/quad_plant.hpp, with the FC's two
throttle filters the plant does not model):

    f / g  =  exp(c_run) x biquad_acc( lag_tau( o(u(t - d))^n ) ) x (V / v_ref)^(n m)  -  drag_dz v_up / g

  u     the throttle the FC was given (rcData): cmd.csv's (the board's law, override on) or, on a piloted flight,
        fc_rc.csv's throttle channel (the pilot's stick)
  o     the collective motor output the FC makes of it, from the drone's own `dump all` (each drone's throttle path
        is checked identical): min_check and the throttle curve (thr_mid / thr_expo) to rcCommand, then RC smoothing
        (rc.c, a PT3 at rc_smoothing_throttle_cutoff 10 Hz) and throttle boost (mixer.c, throttle_boost 5: half the
        throttle's 15 Hz high-pass added), then thrust_linear's compensation and application and the motor range
        with dynamic idle -- plant.QuadPlant's own functions for the static parts (chain_parts)
  lag_tau  the rotor's first-order lag, on the thrust (as the plant's motor_tau_s)
  biquad_acc  the FC's accelerometer filter, acc_lpf_hz: 10 Hz or 100 Hz by the run's date (ACC_RUNS)
  f     the IMU's specific force along body z (MSP_RAW_IMU az, 512 counts a g): the thrust per mass less the
        body-z drag, which v_up (the board's ESKF body-z velocity; on a piloted flight the IMU's own vertical
        speed, high-passed) corrects, with drag_dz fitted (`--dz free`) or held
  V     the loaded pack voltage (cmd.csv v_bat, else fc_battery.csv); a run without one (the piloted flights)
        gets a linear trend in time in its place
  d, tau  each run's own dead time (below 0 too: the IMU is stamped on its MSP reply, the RC on its send) and
        rotor lag, on a grid

n is the APPARENT exponent: the pack's sag through its fast resistance moves with the thrust (V is logged through the
FC's 0.33 Hz display filter at 1 Hz, so a fit cannot take it out), and it reads n low. The plant's own exponent is the
one at which the plant, flown the same way and read by this same fit, gives the same number
(test_fit_thrust_chain.py, tools/ros2/plant/gollum.yaml `fit.thrust_chain`).

Each run is cut to where it flew: an autonomous run to its airborne phases with the override on, above 0.3 m and past
its takeoff's first 0.5 s; a piloted one from 0.5 s after its throttle first reaches 90 % of its own median to 0.5 s
before it last does, armed. 0.1 s means (0.2 s below 40 Hz of IMU); bins more than 4 robust sigmas off the run's own
fit dropped (touch-and-gos, impacts), at the run's best (d, tau), then frozen.

n is pooled over runs with each run's own intercept (and trend or voltage term), per group: `pilot` (a person's
throttle, excursions of +-30 % about the hover), `auto_<drone>` (the board's hover law: +-5 %). The interval is a
bootstrap over runs (whole runs resampled), and each run's own over 2 s blocks. The voltage exponent m comes from
the auto runs (the pilot's carry no voltage). Closed loop matters: the hover law moves the throttle to cancel the
thrust's own disturbances, which pulls a slope fitted on its +-5 % toward 0; the pilot's excursions are commands,
not corrections, and their slope is what sets n (test_fit_thrust_chain.py flies both through the plant).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
from types import MappingProxyType

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PQ1 = os.path.join(os.path.dirname(REPO), "AIGP-Physical-Qualifier")
FLIGHTLOGS = os.path.join(os.path.dirname(REPO), "flightlogs")
sys.path[:0] = [HERE, os.path.join(REPO, "tools", "ros2")]
import fit_gollum_plant as fgp  # noqa: E402

G = 9.80665
V_REF = 23.2
H_MIN = 0.3             # m above the pad: the ground effect is under 1 % there (Cheeseman-Bennett, 8-inch props)
U_MIN = 0.10            # below it the dynamic idle holds the rotors, not the throttle
BIN_S, BIN_SLOW_S = 0.1, 0.2
DELAYS = tuple(round(x, 3) for x in np.arange(-0.1, 0.241, 0.02))   # s; below 0: the IMU stamped on its MSP reply, the RC on its send
TAUS = tuple(round(x, 3) for x in np.arange(0.0, 0.201, 0.02))
REJECT_K = 4.0
N_LAG0 = 1.8            # the lag's exponent on the grid; refined to the run's own n at its best (d, tau)
VUP_HP_S = 2.0          # s: a piloted flight's IMU vertical speed, its high-pass
AIR = ("TAKEOFF", "HOVER", "COURSE", "GATE_HOLD", "CIRCLE", "SYSID", "LAND", "CLIMB", "DESCEND", "LEVEL", "BOX",
       "APPROACH", "HOLD")
DRONES = ("gollum", "frodo")


# ----------------------------------------------------------------------------------------------- the FC's path
FS = 500.0              # Hz: the grid the FC's filters are run on here (all of them cut at 15 Hz or below, or 100)
PT3_CORR = 1.961459177  # Betaflight's pt3FilterGain cutoff correction, 1 / sqrt(2^(1/3) - 1)
ACC_LPF = (10.0, 100.0)  # acc_lpf_hz across the dumps (10 to 2026-09-19, 100 to 2026-09-22, 10 again): each run picks
# Which acc_lpf_hz a run flew, by run number, from the dumps' folder dates and the run dates in calibration notes and
# docs/FIELD_TRAPS.md 2026-09-22 #1: 10 to 2026-09-18 (Gollum to 0090, Frodo to 0037), 100 from 2026-09-19 (Gollum from
# 0100, Frodo from 0038: run 0038 is the first at-rest record after the change). Gollum 0091-0099 flew 2026-09-19 with
# the change made that morning and no record of which came first: the data choose there.
ACC_RUNS = MappingProxyType(dict(gollum=((0, 90, (10.0,)), (91, 99, ACC_LPF), (100, 999, (100.0,))),
                                 frodo=((0, 37, (10.0,)), (38, 999, (100.0,)))))


def dump_fc(dump_path, pid_profile=2):
    """The plant's fc dict (every Betaflight term on) from a `dump all`, as bundle.py builds it, and the throttle's two
    filters the plant does not model (gollum.yaml, NOT modelled): RC smoothing (rc.c: a PT3 on rcCommand at
    rc_smoothing_throttle_cutoff) and throttle boost (mixer.c: throttle_boost / 10 x the throttle less its PT1 at
    throttle_boost_cutoff, added)."""
    import bundle
    text = open(dump_path, encoding="utf-8", errors="replace").read()
    g, p, r = bundle._dump_settings(text, pid_profile)
    prof = f"PID profile {pid_profile}"

    def num(d, key, where=""):
        return float(d[key])
    fc = dict(min_check=num(g, "min_check"), idle=num(g, "dshot_idle_value") / 10000.0)
    fc.update(bundle.fc_terms({"fc_terms": {"all": list(bundle.FC_TERMS)}}, "all", g, p, r, bundle._dump_features(text),
                              num, prof))
    smooth = num(g, "rc_smoothing_throttle_cutoff") if g.get("rc_smoothing") == "ON" else 0.0
    if g.get("rc_smoothing") == "ON" and smooth <= 0.0:
        raise SystemExit(f"{dump_path}: rc_smoothing_throttle_cutoff 0 is the automatic cutoff, which this does not emulate")
    fc.update(rc_smooth_hz=smooth, boost=num(p, "throttle_boost") / 10.0, boost_hz=num(p, "throttle_boost_cutoff"))
    return fc


def _plant_fc(fc):
    import plant as pm
    af = dict(mass_kg=1.8, arm_m=0.18, ixx=0.012, iyy=0.014, izz=0.022, twr=6.0, hover_throttle=0.215, cells=6,
              cell_v_rest=4.1)
    keep = {k: v for k, v in fc.items() if k not in ("rc_smooth_hz", "boost", "boost_hz")}
    return pm.QuadPlant(af, dict(keep, level_limit_deg=55.0, level_strength=50.0, p=[0, 0, 0], i=[0, 0, 0], d=[0, 0, 0],
                                 yaw_rc_rate=1.0, yaw_srate=0.0, yaw_expo=0.0))


def chain_table(fc):
    """o(u), the collective motor output in a steady state, at every whole microsecond 1000..2000 (rcData is an
    integer): plant.QuadPlant.motor_output."""
    P = _plant_fc(fc)
    us = np.arange(1000, 2001)
    return us, np.array([P.motor_output((x - 1000) / 1000.0) for x in us])


def chain_parts(fc):
    """The throttle path in its two static halves, with the filters between them: c(u), rcCommand's throttle (min_check
    and the curve) at every whole microsecond; o(c), the collective motor output of a mixer throttle c (dynamic idle's
    0.01 floor, thrust_linear's compensation and application, the motor range) on a 4001-point grid. o(c(u)) is
    motor_output(u) to the grid's interpolation (checked)."""
    P = _plant_fc(fc)
    us, full = chain_table(fc)
    c = np.array([P.fc_throttle((x - 1000) / 1000.0) for x in us])
    dyn = P.fc["dyn_idle_min_rpm"] > 0.0
    low = 0.0 if dyn else P.fc["idle"]

    def g(x):
        x = max(x, 0.01) if dyn else x
        return min(max(low + (1.0 - low) * P.tl_apply(P.tl_compensate(x)), low), 1.0)
    cg = np.linspace(0.0, 1.0, 4001)
    og = np.array([g(x) for x in cg])
    err = float(np.max(np.abs(np.interp(c, cg, og) - full)))
    if err > 1e-4:
        raise SystemExit(f"fit_thrust_chain: o(c(u)) is {err:.2e} off motor_output(u)")
    return dict(us=us, c=c, cg=cg, o=og, full=full, rc_smooth_hz=fc["rc_smooth_hz"], boost=fc["boost"],
                boost_hz=fc["boost_hz"])


def _filt(b, a, x):
    """lfilter started at x[0]'s steady state."""
    from scipy.signal import lfilter, lfilter_zi
    zi = lfilter_zi(b, a) * x[0]
    return lfilter(b, a, x, zi=zi)[0]


def _pt1(x, k):
    return _filt([k], [1.0, -(1.0 - k)], x)


def pt1_gain(f_hz, fs=FS):
    """Betaflight pt1FilterGain."""
    w = 2.0 * np.pi * f_hz / fs
    return w / (w + 1.0)


def pt3(x, f_hz, fs=FS):
    """Betaflight's PT3 (pt3FilterGain: each stage at RC = 1 / (2 pi PT3_CORR f))."""
    rc = 1.0 / (2.0 * np.pi * PT3_CORR * f_hz)
    k = (1.0 / fs) / (rc + 1.0 / fs)
    return _pt1(_pt1(_pt1(x, k), k), k)


def biquad_lpf(x, f_hz, fs=FS):
    """Betaflight's biquad low-pass (RBJ, Q 1 / sqrt 2): the accelerometer's acc_lpf_hz."""
    if f_hz >= fs / 2.0:
        return x
    w = 2.0 * np.pi * f_hz / fs
    sn, cs = np.sin(w), np.cos(w)
    al = sn / (2.0 / np.sqrt(2.0))
    b = np.array([(1.0 - cs) / 2.0, 1.0 - cs, (1.0 - cs) / 2.0]) / (1.0 + al)
    a = np.array([1.0, -2.0 * cs / (1.0 + al), (1.0 - al) / (1.0 + al)])
    return _filt(b, a, x)


def predict(r, d, tau, ch, n, acc_hz, fs=FS):
    """The thrust the FC's path makes of the run's throttle, as the accelerometer sees it, in units of o^n: rcData held
    (the logged throttle, delayed by d) -> c(u) -> RC smoothing -> throttle boost -> o(c) -> ^n -> the rotor's lag tau
    -> the accelerometer's biquad. (grid times, that thrust, rcData on the grid)."""
    t0, t1 = max(r["ut"][0] + d, r["t"][0]), min(r["ut"][-1] + d, r["t"][-1])
    if t1 - t0 < 2.0:
        return None
    tg = np.arange(t0, t1, 1.0 / fs)
    k = np.clip(np.searchsorted(r["ut"], tg - d, side="right") - 1, 0, len(r["ut"]) - 1)
    ug = r["u"][k]
    c = np.interp(np.clip(np.round(1000.0 + 1000.0 * ug), 1000, 2000), ch["us"], ch["c"])
    if ch["rc_smooth_hz"] > 0.0:
        c = pt3(c, ch["rc_smooth_hz"], fs)
    if ch["boost"] > 0.0:
        c = np.clip(c + ch["boost"] * (c - _pt1(c, pt1_gain(ch["boost_hz"], fs))), 0.0, 1.0)
    th = np.interp(c, ch["cg"], ch["o"]) ** n
    if tau > 0.0:
        th = _pt1(th, (1.0 / fs) / (tau + 1.0 / fs))
    return tg, biquad_lpf(th, acc_hz, fs), ug


def newest_dump(drone):
    for root in (os.path.join(REPO, "onboard", "fc_config", drone), os.path.join(PQ1, "onboard", "fc_config", drone)):
        ds = sorted(glob.glob(os.path.join(root, "*", "dump_all.txt")))
        if ds:
            return ds[-1]
    return None


# ----------------------------------------------------------------------------------------------- the runs
def default_runs():
    seen, out = set(), []
    for drone in DRONES:
        for root in (os.path.join(PQ1, "Logs", drone), os.path.join(FLIGHTLOGS, drone)):
            for p in sorted(glob.glob(os.path.join(root, "0*"))):
                k = (drone, os.path.basename(p))
                if k in seen or not (os.path.isdir(os.path.join(p, "csv")) or os.path.exists(os.path.join(p, "flight.aigplog"))):
                    continue
                seen.add(k)
                out.append(p)
    return out


def drone_of(run):
    parts = os.path.normpath(run).split(os.sep)
    for x in reversed(parts):
        if x in DRONES:
            return x
    name = os.path.join(run, "meta.json")
    if os.path.exists(name) and os.path.getsize(name):
        try:
            return json.load(open(name)).get("drone") or "gollum"
        except ValueError:
            pass
    return "gollum"


def csv_dir(run, export_dir):
    """The run's csv/ if it has the topics this reads, else its flight.aigplog exported (the logs' own csv/ folders are
    partial on some runs: 0081-0086 carry fc_rc and fc_imu only in the binary log)."""
    c = os.path.join(run, "csv")
    need = ("fc_imu.csv",)
    log = os.path.join(run, "flight.aigplog")
    have = os.path.isdir(c) and all(os.path.exists(os.path.join(c, x)) for x in need) and (
        os.path.exists(os.path.join(c, "cmd.csv")) or (os.path.exists(os.path.join(c, "fc_rc.csv")) and not os.path.exists(log)))
    if have:
        return run
    if not os.path.exists(log) or not export_dir:
        return None
    out = os.path.join(export_dir, drone_of(run), os.path.basename(run))
    if not os.path.isdir(os.path.join(out, "csv")):
        os.makedirs(out, exist_ok=True)
        subprocess.run([sys.executable, "-s", os.path.join(REPO, "onboard", "export_aigplog.py"), log, "--out",
                        os.path.join(out, "csv")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        for f in ("events.txt", "replay_vision_track.csv"):
            if os.path.exists(os.path.join(run, f)):
                with open(os.path.join(run, f), "rb") as a, open(os.path.join(out, f), "wb") as b:
                    b.write(a.read())
    return out


def _col(d, *names):
    for n in names:
        if d is not None and n in d:
            return d[n]
    return None


def load(run, export_dir=None, vup_hp_s=VUP_HP_S):
    """The run's series, or None when it has no throttle the FC flew and no specific force."""
    src = csv_dir(run, export_dir)
    if src is None:
        return None
    rd = fgp.rd
    imu = rd(src, "fc_imu.csv")
    if imu is None or len(imu["t_mono_s"]) < 100:
        return None
    t = imu["t_mono_s"]
    f = _col(imu, "az", "acc_z") / 512.0
    cmd, rc, st, bat = rd(src, "cmd.csv"), rd(src, "fc_rc.csv"), rd(src, "fc_status.csv"), rd(src, "fc_battery.csv")
    out = dict(name=os.path.basename(run), drone=drone_of(run), t=t, f=f, imu_hz=float(len(t) / max(t[-1] - t[0], 1e-6)),
               V=None, h=None)
    ph = fgp.phases(src)
    if cmd is not None and "throttle" in cmd and np.isfinite(cmd["throttle"]).sum() > 100:
        ok = np.isfinite(cmd["throttle"]) & ((cmd["override"] > 0.5) if "override" in cmd else True)
        if ok.sum() < 100:
            return None
        out.update(kind="auto", ut=cmd["t_mono_s"][ok], u=cmd["throttle"][ok])
        out["h"] = (cmd["t_mono_s"], cmd["z_up"], cmd["vz_up"])
        est = rd(src, "est.csv")
        if est is not None and all(k in est for k in ("vx", "vy", "vz", "roll_deg", "pitch_deg", "yaw_deg")):
            # the body-z velocity (up): the ESKF's NED velocity in its own FRD attitude (nose-up positive), R^T v
            R = fgp.rot(np.radians(est["roll_deg"]), np.radians(est["pitch_deg"]), np.radians(est["yaw_deg"]))
            vb = np.einsum("nji,nj->ni", R, np.column_stack([est["vx"], est["vy"], est["vz"]]))
            ok = np.isfinite(vb[:, 2])
            out["vbz"] = (est["t_mono_s"][ok], -vb[ok, 2])
        if "v_bat" in cmd and np.isfinite(cmd["v_bat"]).sum() > 10:
            m = np.isfinite(cmd["v_bat"])
            out["V"] = (cmd["t_mono_s"][m], cmd["v_bat"][m])
        sp = fgp.spans(ph, AIR)
        to = fgp.spans(ph, ("TAKEOFF",))
        out["spans"] = [(a if not any(abs(a - x) < 1e-6 for x, _ in to) else a + 0.5, b) for a, b in sp]
        if not out["spans"]:
            return None
    elif rc is not None and "manual" in os.path.basename(run):
        # a piloted flight: the FC flew the pilot's stick (rcData), logged at the RC rate
        thr = _col(rc, "fn3", "throttle_us")
        if thr is None or len(thr) / max(rc["t_mono_s"][-1] - rc["t_mono_s"][0], 1e-6) < 15.0:
            return None
        u = (thr - 1000.0) / 1000.0
        fly = u[u >= 0.15]
        if len(fly) < 50:
            return None
        u_h = float(np.median(fly))
        hi = np.where(u >= 0.9 * u_h)[0]
        out.update(kind="pilot", ut=rc["t_mono_s"], u=u, spans=[(rc["t_mono_s"][hi[0]] + 0.5, rc["t_mono_s"][hi[-1]] - 0.5)])
        tp = os.path.join(src, "replay_vision_track.csv")
        if os.path.exists(tp):
            with open(tp) as fh:
                rr = list(csv.DictReader(fh))
            # the vision replay's track (tools/replay/replay_vision.py): its vertical speed for the body-z drag only;
            # its height drifts below the pad on 0077 (p5 -0.48 m), so it never cuts the run
            out["vup_replay"] = (np.array([float(x["t_mono_s"]) for x in rr]), -np.array([float(x["v_d"]) for x in rr]))
            col = {k: np.array([float(x[k]) for x in rr]) for k in ("v_n", "v_e", "v_d", "roll_deg", "pitch_deg", "yaw_deg")}
            R = fgp.rot(np.radians(col["roll_deg"]), np.radians(col["pitch_deg"]), np.radians(col["yaw_deg"]))
            vb = np.einsum("nji,nj->ni", R, np.column_stack([col["v_n"], col["v_e"], col["v_d"]]))
            out["vbz_replay"] = (out["vup_replay"][0], -vb[:, 2])
        att = rd(src, "fc_attitude.csv")
        if att is not None and len(att["t_mono_s"]) > 50:
            out["vup_imu"] = (t, vup_from_imu(t, f, att, vup_hp_s))
    else:
        return None
    if out["V"] is None and bat is not None and np.isfinite(bat["voltage_v"]).sum() > 5:
        m = np.isfinite(bat["voltage_v"]) & (bat["voltage_v"] > 10.0)
        if m.sum() > 5:
            out["V"] = (bat["t_mono_s"][m], bat["voltage_v"][m])
    if st is not None and "armed" in st:
        out["armed"] = (st["t_mono_s"], st["armed"])
    return out


# ----------------------------------------------------------------------------------------------- the fit

def vup_from_imu(t, f, att, hp_s=VUP_HP_S):
    """A piloted flight's vertical speed from its IMU alone (it logs no estimate): the body-z specific force levelled by
    the FC's roll and pitch, less 1 g, integrated and high-passed at hp_s (VUP_HP_S) (the accelerometer's offset and the
    level's error drift it otherwise). m/s on the IMU's clock; checked against the vision replay's on 0077 and 0078."""
    rr = np.radians(np.interp(t, att["t_mono_s"], att["roll_deg"]))
    pp = np.radians(np.interp(t, att["t_mono_s"], att["pitch_deg"]))
    a = G * (f * np.cos(rr) * np.cos(pp) - 1.0)
    dt = np.clip(np.diff(t, prepend=t[0]), 0.0, 0.2)
    v = np.cumsum(a * dt)
    out = np.empty(len(v))
    lp = v[0]
    for i in range(len(v)):
        lp += (v[i] - lp) * dt[i] / (hp_s + dt[i])
        out[i] = v[i] - lp
    return out


def bins(r, d, tau, ch, vel="body", n_lag=N_LAG0, acc_hz=ACC_LPF[0]):
    """The run's bins at dead time d, rotor lag tau and accelerometer filter acc_hz: dict of f (the IMU's body-z
    specific force, g), xv (the body-z velocity over g through the same accelerometer filter, s: the drag's regressor,
    f + dz xv is the thrust per mass), o (the collective output whose steady thrust is what the IMU sees: predict()'s
    thrust taken back as its n_lag-th root), u, t, V (or None)."""
    pr = predict(r, d, tau, ch, n_lag, acc_hz)
    if pr is None:
        return None
    tg, thf, ug = pr
    t = r["t"]
    inside = (t >= tg[0]) & (t <= tg[-1])
    o = np.full(len(t), np.nan)
    o[inside] = np.maximum(np.interp(t[inside], tg, thf), 1e-9) ** (1.0 / n_lag)
    uu = np.full(len(t), np.nan)
    uu[inside] = np.interp(t[inside], tg, ug)
    m = inside & np.isfinite(r["f"]) & (np.nan_to_num(uu) >= U_MIN)
    m &= fgp.in_spans(t, r["spans"])
    if "armed" in r:
        m &= np.interp(t, r["armed"][0], r["armed"][1]) > 0.5
    v = np.zeros(len(t))
    if r.get("h") is not None:
        th, hh, vv = r["h"]
        h = np.interp(t, th, hh, left=np.nan, right=np.nan)
        m &= h > H_MIN
        v = np.nan_to_num(np.interp(t, th, vv))
    src = {"body": ("vbz", "vup_imu"), "vertical": ("vup_imu",), "replay": ("vup_replay",), "replay_body": ("vbz_replay",),
           "none": ()}[vel]
    for k in src:
        if r.get(k) is not None:
            v = np.nan_to_num(np.interp(t, r[k][0], r[k][1]))
            break
    if np.any(v != 0.0):
        v = np.interp(t, tg, biquad_lpf(np.interp(tg, t, v), acc_hz))
    V = np.interp(t, r["V"][0], r["V"][1]) if r["V"] is not None else None
    if m.sum() < 50:
        return None
    w = BIN_SLOW_S if r["imu_hz"] < 40 else BIN_S
    tt = t[m]
    k = np.floor((tt - tt[0]) / w).astype(int)
    cnt = np.bincount(k)
    keep = cnt >= max(2, int(0.6 * r["imu_hz"] * w))

    def mean(x):
        return (np.bincount(k, weights=x[m]) / np.maximum(cnt, 1))[keep]
    out = dict(f=mean(r["f"]), xv=mean(v) / G, o=mean(o), u=mean(uu), t=mean(t), V=mean(V) if V is not None else None)
    g = (out["f"] > 0.3) & (out["o"] > 0.05)
    return {a: (b[g] if b is not None else None) for a, b in out.items()}


def design(b, voltage, dz):
    """y and the columns: log o; the drag's (-xv / f, its coefficient dz, when dz is None = fitted; else f + dz xv in
    y); the voltage's log (when voltage and the run has one); the run's own intercept and (no voltage) trend.
    log(f + dz xv) = log f + dz xv / f to 1e-3 (xv / f is ~0.03 at most)."""
    if dz is None:
        y = np.log(b["f"])
        cd = -b["xv"] / b["f"]
    else:
        y = np.log(np.maximum(b["f"] + dz * b["xv"], 1e-3))
        cd = None
    own = [np.ones(len(y))]
    if not voltage or b["V"] is None:
        own.append((b["t"] - b["t"].mean()) / 60.0)
    lv = np.log(b["V"] / V_REF) if (voltage and b["V"] is not None) else None
    return y, np.log(b["o"]), cd, lv, np.column_stack(own)


def _x(lo, cd, lv, own):
    return np.column_stack([lo] + ([cd] if cd is not None else []) + ([lv] if lv is not None else []) + [own])


def fit_run(b, dz, voltage=True):
    """One run's own fit, robust: dict(n, dz, m, rms, keep, c)."""
    y, lo, cd, lv, own = design(b, voltage, dz)
    X = _x(lo, cd, lv, own)
    keep = np.ones(len(y), bool)
    for _ in range(3):
        c, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        res = y - X @ c
        s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < REJECT_K * max(s, 1e-4)
    c, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    res = (y - X @ c)[keep]
    i = 1
    dz_ = dz
    if cd is not None:
        dz_ = float(c[1])
        i = 2
    m = float(c[i] / c[0]) if lv is not None and abs(c[0]) > 1e-6 else None
    return dict(n=float(c[0]), dz=dz_, m=m, rms=float(np.sqrt(np.mean(res ** 2))), keep=keep, c=c,
                c0=float(c[i + (1 if lv is not None else 0)]))


def best_run(r, ch, dz, vel="body", accs=ACC_LPF):
    """The run at its best (d, tau, acc_lpf_hz) by the robust fit's rms (dz held or fitted): dict, or None. The
    accelerometer's filter is chosen by the data too (the dumps say 10 or 100 Hz, and a run carries no date)."""
    best = None
    for acc in accs:
        for d in DELAYS:
            for tau in TAUS:
                b = bins(r, d, tau, ch, vel, N_LAG0, acc)
                if b is None or len(b["f"]) < 40:
                    continue
                ft = fit_run(b, dz)
                if best is None or ft["rms"] < best["rms"]:
                    best = dict(ft, d=d, tau=tau, acc=acc, b=b)
    if best is None:
        return None
    for _ in range(3):                    # the lag's exponent to the run's own n
        if not 0.5 < best["n"] < 4.0:
            break
        b = bins(r, best["d"], best["tau"], ch, vel, best["n"], best["acc"])
        best.update(fit_run(b, dz), b=b)
    b = best["b"]
    best["b"] = {k: (v[best["keep"]] if v is not None else None) for k, v in b.items()}
    y = np.log(best["b"]["f"])
    best["r2"] = float(1.0 - best["rms"] ** 2 / max(np.var(y), 1e-12))
    best["n_bins"] = int(len(y))
    best["dropped"] = int((~best["keep"]).sum())
    return best


def pooled(fits, dz, voltage=True):
    """n (dz when None, m when the runs carry a voltage) common to the runs, each run its own intercept (and trend
    where it has no voltage): (n, dz, m)."""
    parts = [design(b, voltage, dz) for b in fits]
    has_d = dz is None
    has_v = voltage and any(p[3] is not None for p in parts)
    N = sum(len(p[0]) for p in parts)
    k0 = 1 + int(has_d) + int(has_v)
    X = np.zeros((N, k0 + sum(p[4].shape[1] for p in parts)))
    i = j = 0
    for y, lo, cd, lv, own in parts:
        k = len(y)
        X[i:i + k, 0] = lo
        if has_d:
            X[i:i + k, 1] = cd
        if has_v and lv is not None:
            X[i:i + k, 1 + int(has_d)] = lv
        X[i:i + k, k0 + j:k0 + j + own.shape[1]] = own
        i += k
        j += own.shape[1]
    y = np.concatenate([p[0] for p in parts])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    n = float(c[0])
    return n, (float(c[1]) if has_d else dz), (float(c[1 + int(has_d)] / c[0]) if has_v else None)


def boot_runs(fits, dz, B, seed, voltage=True):
    """(n, dz, m) over B resamplings of whole runs."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(fits), len(fits))
        out.append(pooled([fits[i] for i in pick], dz, voltage))
    n = np.array([x[0] for x in out])
    d = np.array([x[1] for x in out]) if dz is None else None
    m = np.array([x[2] for x in out]) if out[0][2] is not None else None
    return n, d, m


def boot_blocks(b, dz, B, seed, block_s=2.0):
    """One run's n over B resamplings of its 2 s blocks (the run's own d, tau and kept bins)."""
    rng = np.random.default_rng(seed)
    blk = np.floor((b["t"] - b["t"][0]) / block_s).astype(int)
    ub = np.unique(blk)
    idx_of = {k: np.where(blk == k)[0] for k in ub}
    ns = []
    for _ in range(B):
        idx = np.concatenate([idx_of[k] for k in rng.choice(ub, len(ub))])
        y, lo, cd, lv, own = design({k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in b.items()}, True, dz)
        c, *_ = np.linalg.lstsq(_x(lo, cd, lv, own), y, rcond=None)
        ns.append(c[0])
    return np.array(ns)


def hover_u(ch, o_h):
    """The throttle whose collective output is o_h (steady)."""
    us, otab = ch["us"], ch["full"]
    return float((np.interp(o_h, otab, us) - 1000.0) / 1000.0)


def q(x, p):
    return [round(float(v), 3) for v in np.percentile(x, p)]


# ----------------------------------------------------------------------------------------------- the voltage
def _thrust(b, dz):
    return np.log(np.maximum(b["f"] + dz * b["xv"], 1e-3))


def m_at_n(fits, n, dz):
    """The voltage exponent with n and dz held: log(f + dz xv) - n log o = n m log(V / v_ref) + c_run."""
    fits = [b for b in fits if b["V"] is not None]
    if len(fits) < 2:
        return None
    N = sum(len(b["f"]) for b in fits)
    X = np.zeros((N, 1 + len(fits)))
    y = np.zeros(N)
    i = 0
    for j, b in enumerate(fits):
        k = len(b["f"])
        y[i:i + k] = _thrust(b, dz) - n * np.log(b["o"])
        X[i:i + k, 0] = n * np.log(b["V"] / V_REF)
        X[i:i + k, 1 + j] = 1.0
        i += k
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(c[0])


def m_between(fits, n, dz):
    """The voltage exponent across runs: each run's mean of (log(f + dz xv) / n - log o) against its mean log V, one
    intercept per airframe window (WINDOWS): (m, rows), m None where too few runs."""
    rows = []
    for b in fits:
        if b["V"] is None or b.get("window") is None:
            continue
        rows.append((b["window"], float(np.mean(_thrust(b, dz) / n - np.log(b["o"]))), float(np.mean(np.log(b["V"] / V_REF)))))
    ws = sorted(set(w for w, _, _ in rows))
    if len(rows) < 4:
        return None, rows
    X = np.zeros((len(rows), 1 + len(ws)))
    y = np.zeros(len(rows))
    for i, (w, yy, lv) in enumerate(rows):
        X[i, 0] = lv
        X[i, 1 + ws.index(w)] = 1.0
        y[i] = yy
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(c[0]), rows


# Airframe windows: runs one airframe flew between hardware changes (its hover throttle at v_ref steps between them,
# printed per run below). Gollum: the noodle landing gear to 2026-09-20, the new gear from 2026-09-21 (PQ1 notes,
# pad_camera_height_m; gollum.yaml fit.thrust_map: 0.228-0.238, then 0.209-0.215). Frodo: its new gear from 2026-09-20.
WINDOWS = MappingProxyType(dict(gollum=((0, 119, "gollum to 2026-09-19"), (120, 141, "gollum 2026-09-20"), (150, 999, "gollum 2026-09-21/22")),
                                frodo=((0, 146, "frodo to 2026-09-20 am"), (147, 999, "frodo 2026-09-20 pm on"))))


def acc_of(drone, name):
    """The acc_lpf_hz values a run may have flown (ACC_RUNS); both when its number is not known."""
    try:
        k = int(name[:4])
    except ValueError:
        return ACC_LPF
    for a, b, acc in ACC_RUNS.get(drone, ()):
        if a <= k <= b:
            return acc
    return ACC_LPF


def window_of(drone, name):
    try:
        k = int(name[:4])
    except ValueError:
        return None
    for a, b, w in WINDOWS.get(drone, ()):
        if a <= k <= b:
            return w
    return None


# ----------------------------------------------------------------------------------------------- the pack
def pack_step(src):
    """The pack's resistance from the takeoff's current step: the resting voltage and current over the 3 s before the
    arm, the loaded ones over the hover's first 5 s past its first 2 (fc_battery.csv, ~1 Hz, the FC's own filtered
    voltage). (r_int ohm, V rest, V load, I rest, I load) or None."""
    bat = fgp.rd(src, "fc_battery.csv")
    if bat is None or "amps" not in bat:
        return None
    ph = fgp.phases(src)
    arm = [t for t, n in ph if n == "ARMED_IDLE"]
    hov = fgp.spans(ph, ("HOVER",))
    if not arm or not hov:
        return None
    t, V, I = bat["t_mono_s"], bat["voltage_v"], bat["amps"]
    pre = (t > arm[0] - 3.0) & (t < arm[0]) & np.isfinite(V) & (V > 10)
    a0, a1 = hov[0][0] + 2.0, min(hov[0][1], hov[0][0] + 7.0)
    load = (t > a0) & (t < a1) & np.isfinite(V) & (V > 10)
    if pre.sum() < 1 or load.sum() < 2:
        return None
    vr, ir, vl, il = float(np.median(V[pre])), float(np.median(I[pre])), float(np.median(V[load])), float(np.median(I[load]))
    if il - ir < 5.0:
        return None
    return (vr - vl) / (il - ir), vr, vl, ir, il


VBAT_DISPLAY_HZ = 1.0 / 3.0    # vbat_display_lpf_period 30: the FC's voltage, a PT1 at 1 / (30 / 10) Hz (MSP_ANALOG)
PACK_FS = 50.0
PACK_TAU0 = (0.0, 0.2, 0.4, 0.7, 1.0)   # s: a lag on the fast branch beyond the FC's current meter's (ibat 1 Hz)
PACK_TAU1 = (5.0, 8.0, 12.0, 20.0)      # s: the slow branch's (charge diffusion)


def pack_branches(src):
    """The pack in time over the takeoff (8 s before the arm to 40 s past the takeoff, or the landing): the FC's
    logged voltage (its display PT1 applied to the model) against its logged current, V = V0 + s t - R0 PT1_tau0(I) -
    R1 PT1_tau1(I), (R0, R1) by least squares at each (tau0, tau1). dict(tau0: (rms V, R0, R1, tau1)) at each tau0's
    best tau1, or None (no step of 5 A, a current over 25 A: a course climb, which 1 Hz cannot follow)."""
    bat = fgp.rd(src, "fc_battery.csv")
    if bat is None or "amps" not in bat:
        return None
    ph = fgp.phases(src)
    first = {}
    for t, n in ph:
        first.setdefault(n, t)
    if "TAKEOFF" not in first or "ARMED_IDLE" not in first:
        return None
    t_to = first["TAKEOFF"]
    tb, V, I = bat["t_mono_s"], bat["voltage_v"], bat["amps"]
    sel = (tb >= first["ARMED_IDLE"] - 8.0) & (tb <= min(first.get("LAND", np.inf), t_to + 40.0)) & np.isfinite(V) & (V > 10)
    if sel.sum() < 15 or np.ptp(I[sel]) < 5.0 or I[sel].max() > 25.0:
        return None
    tb, V, I = tb[sel], V[sel], I[sel]
    tg = np.arange(tb[0], tb[-1], 1.0 / PACK_FS)
    Ig = np.interp(tg, tb, I)

    def pt1(x, tau):
        if tau <= 0.0:
            return x
        return _pt1(x, (1.0 / PACK_FS) / (tau + 1.0 / PACK_FS))
    disp = 1.0 / (2.0 * np.pi * VBAT_DISPLAY_HZ)
    out = {}
    for t0 in PACK_TAU0:
        best = None
        for t1 in PACK_TAU1:
            cols = (np.ones(len(tg)), (tg - t_to) / 60.0, -pt1(Ig, t0), -pt1(Ig, t1))
            X = np.column_stack([np.interp(tb, tg, pt1(c, disp)) for c in cols])
            cf, *_ = np.linalg.lstsq(X, V, rcond=None)
            rms = float(np.sqrt(np.mean((V - X @ cf) ** 2)))
            if best is None or rms < best[0]:
                best = (rms, float(cf[2]), float(cf[3]), t1)
        out[t0] = best
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--dz", default="free", help="the body-z drag, 1/s: `free` (fitted with n, the default) or a value held")
    ap.add_argument("--vel", choices=("body", "vertical", "replay", "replay_body", "none"), default="body",
                    help="the drag's velocity: `body` the body-z velocity (the ESKF's on an autonomous run; a piloted one "
                         "has only its IMU's vertical speed), `vertical` the vertical speed, `replay` the vision replay's "
                         "(0077, 0078), `none`")
    ap.add_argument("--vup-hp-s", type=float, default=VUP_HP_S, help="a piloted flight's IMU vertical speed: its high-pass, s")
    ap.add_argument("--acc-lpf", choices=("runs", "data"), default="runs",
                    help="the accelerometer filter: `runs` by run number (ACC_RUNS), `data` chosen by each run's fit")
    ap.add_argument("--export-dir", default=None, help="where a run without a usable csv/ is exported to")
    a = ap.parse_args(argv)
    dz = None if a.dz == "free" else float(a.dz)
    runs = a.runs or default_runs()
    tables, dumps = {}, {}
    for drone in DRONES:
        dp = newest_dump(drone)
        if dp:
            dumps[drone] = os.path.relpath(dp, os.path.dirname(REPO))
            tables[drone] = chain_parts(dump_fc(dp))
    report = dict(dumps=dumps, dz=a.dz, vel=a.vel, runs=[], groups={})
    if "gollum" in tables and "frodo" in tables:
        same = float(np.max(np.abs(tables["gollum"]["full"] - tables["frodo"]["full"])))
        report["chain_gollum_vs_frodo_max_abs"] = same
        print(f"the throttle path: Gollum's dump {dumps['gollum']} and Frodo's {dumps['frodo']}: o(u) differ by at most "
              f"{same:.2e} over 1000-2000 us")
    by_group, packs, branches = {}, [], []
    for p in runs:
        r = load(p, a.export_dir, a.vup_hp_s)
        if r is None:
            continue
        table = tables.get(r["drone"], tables["gollum"])
        best = best_run(r, table, dz, a.vel, ACC_LPF if a.acc_lpf == "data" else acc_of(r["drone"], r["name"]))
        if best is None:
            continue
        b = best["b"]
        b["window"] = window_of(r["drone"], r["name"])
        b["name"], b["drone"] = r["name"], r["drone"]
        grp = "pilot" if r["kind"] == "pilot" else f"auto_{r['drone']}"
        nb = boot_blocks(b, dz, 300, 1)
        lo = np.log(b["o"])
        row = dict(run=r["name"], drone=r["drone"], group=grp, window=b["window"], imu_hz=round(r["imu_hz"], 1),
                   bins=best["n_bins"], dropped=best["dropped"], airborne_s=round(float(b["t"][-1] - b["t"][0]), 1),
                   delay_s=best["d"], lag_s=best["tau"], acc_lpf_hz=best["acc"], r2=round(best["r2"], 3), rms=round(best["rms"], 4), n=round(best["n"], 3),
                   n_block_p025_p975=q(nb, [2.5, 97.5]), dz=round(best["dz"], 3),
                   m=None if best["m"] is None else round(best["m"], 3),
                   u_p02_p98=q(b["u"], [2, 98]), o_p02_p98=q(b["o"], [2, 98]), log_o_sd=round(float(np.std(lo)), 4),
                   f_p02_p98=q(b["f"], [2, 98]), xv_sd=round(float(np.std(b["xv"]) * G), 3),
                   V=None if b["V"] is None else [round(float(b["V"].min()), 2), round(float(b["V"].max()), 2)])
        report["runs"].append(row)
        by_group.setdefault(grp, []).append(b)
        src = csv_dir(p, a.export_dir)
        ps = pack_step(src) if (src and r["kind"] == "auto") else None
        if ps is not None:
            packs.append(dict(run=r["name"], drone=r["drone"], r_int=round(ps[0], 4), v_rest=ps[1], v_load=ps[2],
                              i_rest=ps[3], i_load=ps[4]))
        pb = pack_branches(src) if (src and r["kind"] == "auto") else None
        if pb is not None and pb[0.0][2] >= 0.0 and 0.0 < pb[0.0][1] < 0.15:    # both branches positive at tau0 0
            branches.append(dict(run=r["name"], drone=r["drone"], fits=pb))
        print(f"{grp:12s} {r['name']:40s} {row['airborne_s']:6.1f}s bins {row['bins']:4d} (-{row['dropped']}) "
              f"u {row['u_p02_p98'][0]:.3f}-{row['u_p02_p98'][1]:.3f} log-o sd {row['log_o_sd']:.3f} v sd {row['xv_sd']:.2f} "
              f"d {best['d']:.2f} tau {best['tau']:.2f} acc {best['acc']:.0f} R2 {row['r2']:.2f} n {row['n']:.2f} {row['n_block_p025_p975']} "
              f"dz {row['dz']:.2f}" + (f" m {row['m']:.2f}" if row['m'] is not None else ""))
    for grp, fits in sorted(by_group.items()):
        n, dzp, m = pooled(fits, dz)
        ns, ds, ms = boot_runs(fits, dz, a.boot, 7)
        g = dict(runs=len(fits), bins=int(sum(len(b["f"]) for b in fits)), n=round(n, 3), n_p025_p975=q(ns, [2.5, 97.5]),
                 n_p05_p95=q(ns, [5, 95]), dz=round(dzp, 3),
                 per_run_n_p10_p50_p90=q([x["n"] for x in report["runs"] if x["group"] == grp], [10, 50, 90]),
                 u_p02_p98=q(np.concatenate([b["u"] for b in fits]), [2, 98]),
                 o_p02_p98=q(np.concatenate([b["o"] for b in fits]), [2, 98]))
        if ds is not None:
            g.update(dz_p025_p975=q(ds, [2.5, 97.5]), n_dz_corr=round(float(np.corrcoef(ns, ds)[0, 1]), 3))
        if m is not None:
            g.update(m_with_n=round(m, 3), m_with_n_p025_p975=q(ms, [2.5, 97.5]))
        report["groups"][grp] = g
        print(f"POOLED {grp}: {g}")
    # the voltage and each run's hover throttle, at the pilot's n and drag
    if "pilot" in report["groups"]:
        n_star, dz_star = report["groups"]["pilot"]["n"], report["groups"]["pilot"]["dz"]
        rng = np.random.default_rng(11)
        volt = {}
        for grp, fits in sorted(by_group.items()):
            if not grp.startswith("auto"):
                continue
            m0 = m_at_n(fits, n_star, dz_star)
            bs = [m_at_n([fits[i] for i in rng.integers(0, len(fits), len(fits))], n_star, dz_star) for _ in range(a.boot)]
            mb, rows = m_between(fits, n_star, dz_star)
            bsb = []
            for _ in range(a.boot):
                x, _ = m_between([fits[i] for i in rng.integers(0, len(fits), len(fits))], n_star, dz_star)
                if x is not None:
                    bsb.append(x)
            lv = [x[2] for x in rows]
            volt[grp] = dict(n_held=n_star, dz_held=dz_star, m_within=None if m0 is None else round(m0, 3),
                             m_within_p025_p975=q([x for x in bs if x is not None], [2.5, 97.5]),
                             m_between=None if mb is None else round(mb, 3),
                             m_between_p025_p975=q(bsb, [2.5, 97.5]) if bsb else None, between_runs=len(rows),
                             between_V=[round(float(V_REF * np.exp(min(lv))), 2), round(float(V_REF * np.exp(max(lv))), 2)] if lv else None)
            table = tables.get(fits[0]["drone"], tables["gollum"])
            for b in fits:
                if b["V"] is None or m0 is None:
                    continue
                c = float(np.mean(_thrust(b, dz_star) / n_star - np.log(b["o"]) - m0 * np.log(b["V"] / V_REF)))
                for row in report["runs"]:
                    if row["run"] == b["name"] and row["drone"] == b["drone"]:
                        row["hover_u_at_v_ref"] = round(hover_u(table, float(np.exp(-c))), 4)
            print(f"VOLTAGE {grp}: {volt[grp]}")
            hs = [(x["run"], x.get("hover_u_at_v_ref")) for x in report["runs"] if x["group"] == grp]
            print(f"HOVER at v_ref {grp}: " + " ".join(f"{n_[:4]}:{h:.3f}" for n_, h in hs if h is not None))
        report["voltage"] = volt
    if packs:
        report["pack"] = dict(runs=packs)
        for drone in DRONES:
            sel = [x for x in packs if x["drone"] == drone]
            if sel:
                report["pack"][drone] = dict(runs=len(sel), r_int_p10_p50_p90=q([x["r_int"] for x in sel], [10, 50, 90]),
                                             i_hover_p10_p50_p90=q([x["i_load"] for x in sel], [10, 50, 90]),
                                             v_rest_range=[round(min(x["v_rest"] for x in sel), 2), round(max(x["v_rest"] for x in sel), 2)])
                print(f"PACK {drone}: {report['pack'][drone]}")
    for drone in DRONES:
        sel = [x["fits"] for x in branches if x["drone"] == drone]
        if not sel:
            continue
        rel = {t0: q([f[t0][0] / f[0.0][0] for f in sel], [25, 50, 75]) for t0 in PACK_TAU0}
        report.setdefault("pack", {})[f"{drone}_branches"] = dict(
            runs=len(sel), R0_fast_p10_p50_p90=q([f[0.0][1] for f in sel], [10, 50, 90]),
            R1_slow_p10_p50_p90=q([f[0.0][2] for f in sel], [10, 50, 90]),
            tau1_s_p10_p50_p90=q([f[0.0][3] for f in sel], [10, 50, 90]),
            rms_mV_median=round(1000.0 * float(np.median([f[0.0][0] for f in sel])), 1),
            rms_vs_instant_by_fast_lag_p25_p50_p75={str(k): v for k, v in rel.items()})
        print(f"PACK BRANCHES {drone}: {report['pack'][f'{drone}_branches']}")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "thrust_chain_fit.json"), "w") as fh:
            json.dump(report, fh, indent=1, default=float)
    return report


if __name__ == "__main__":
    main()
