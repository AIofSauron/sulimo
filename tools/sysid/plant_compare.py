#!/usr/bin/env python3
"""How far is the simulator's Gollum plant from a real flight?  READ-ONLY: prints and plots, writes no plant file.

    python tools/sysid/plant_compare.py RUN_DIR [RUN_DIR ...] [--plant tools/ros2/plant/gollum_plant.yaml] [--out DIR]

RUN_DIR: a run folder holding flight.aigplog (+ meta.json, events.txt), or its csv/ export (export_aigplog.py's layout);
a missing csv/ is exported to a scratch folder. Several runs are compared one by one and then pooled. The tool never
edits the plant file, the simulator or any default: it says what to look at, and the refit stays the team's step
(tools/sysid/fit_*.cpp, fit_gollum_plant.py, then a hand edit of gollum_plant.yaml).

What it does with one flight:
 1. Replays the flight's own commands through the plant. The throttle the FC was given goes through the simulator's
    Betaflight chain (throttle curve, thrust linearisation, airmode: tools/sysid/plant.py's motor_output on the newest
    dump) to a motor duty; with the logged loaded pack voltage and the logged velocity the plant's rotors (native/sim
    rotor.cpp, motor.cpp: the same equations, the same yaml numbers) give the thrust and the rotor-drag ratio, and
    aero.cpp's drag the horizontal force. Predicted body specific force is compared with the IMU's, and the velocity
    change over 1 s windows with the estimator's. The attitude loop is the FC's own (the plant takes motor outputs), so
    it is read as dead time + lag + gain from stick to attitude (fit_gollum_plant.first_order_delay).
 2. Bins the mismatch: horizontal force against speed (drag), vertical force against throttle and tilt (thrust, hover
    throttle, battery sag), attitude response against the sticks.
 3. Prints rough fitted values beside the plant file's, with a block-bootstrap uncertainty, and flags the ones that are off.
 4. Says whether the flight covered enough to fit from, and names what is missing.
 5. Writes one PNG sheet (8 panels of 400x300 px) next to the text.

The plant here is a port of the C++ equations at the level a log can test (static thrust curve with axial inflow, k_h, rotor
and body drag, the Thevenin pack); its replay is one-step-ahead from the LOGGED state, not a free-running simulation.
No environment variable is read.
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
G = 9.80665
DEFAULT_PLANT = os.path.join(REPO, "tools", "ros2", "plant", "gollum_plant.yaml")
SPEED_EDGES = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 99.0]
TILT_EDGES = [0.0, 5.0, 15.0, 25.0, 35.0, 90.0]
V_REF = 23.2
BIN_S = 0.1
# what the sim's own attitude chain does to a stick step (diagnostics/2026-10-16_fastest_real_runs_validate_the_plant/
# step_response_check_new_gear.json, nominal plant: dead 0.08 s, lag 0.16 s) and what Gollum's real ANGLE loop measured then
SIM_ATT = dict(delay_s=0.08, tau_s=0.16, gain=0.994)

# ---------------------------------------------------------------------------------------------------------------
# the plant: native/sim rotor.cpp, motor.cpp, battery.cpp, aero.cpp, plant.cpp (the pieces a log can test)
# ---------------------------------------------------------------------------------------------------------------
_J = np.array([0.0, 0.114, 0.142, 0.175, 0.204, 0.235, 0.268, 0.297, 0.330, 0.354, 0.392, 0.418, 0.450, 0.478, 0.506, 0.536, 0.568, 0.603])
_CT = np.array([0.0916, 0.0827, 0.0798, 0.0762, 0.0725, 0.0683, 0.0635, 0.0593, 0.0537, 0.0495, 0.0432, 0.0385, 0.0324, 0.0271, 0.0218, 0.0161, 0.0094, 0.0023]) / 0.0916
_CP = np.array([0.0366, 0.0370, 0.0370, 0.0372, 0.0369, 0.0364, 0.0356, 0.0345, 0.0333, 0.0320, 0.0300, 0.0281, 0.0255, 0.0235, 0.0210, 0.0183, 0.0154, 0.0118]) / 0.0366

PLANT_DEFAULTS = dict(mass_kg=1.745, prop_diameter_m=0.2032, ct0=0.13, cp0=0.050, kv_rpm_per_v=1100.0, winding_r_ohm=0.065,
                      no_load_a=1.0, esc_eff=0.95, drag_dx=0.243, drag_dy=0.243, drag_dz=0.0, k_h=0.009, body_cda_m2=0.025,
                      air_density=1.18, capacity_ah=5.0, cell_v_rest=4.123, pack_r0_ohm=0.061, pack_r1_ohm=0.035,
                      pack_tau1_s=12.0, avionics_a=1.0)


def read_plant_file(path):
    """native/sim/plant_file.cpp's format: `key: value  # note`; numbers only here (vector keys are skipped)."""
    out = {}
    for ln in open(path, encoding="utf-8", errors="replace"):
        body = ln.split("#", 1)[0].strip()
        if ":" not in body:
            continue
        k, v = (s.strip() for s in body.split(":", 1))
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def _interp_x(x, xs, ys):
    """rotor.cpp's interp: linear through the table, the end segments extrapolated."""
    x = np.asarray(x, float)
    k = np.clip(np.searchsorted(xs, x, side="left"), 1, len(xs) - 1)
    t = (x - xs[k - 1]) / (xs[k] - xs[k - 1])
    return ys[k - 1] + t * (ys[k] - ys[k - 1])


class Plant:
    def __init__(self, params):
        p = dict(PLANT_DEFAULTS)
        p.update({k: v for k, v in params.items() if k in PLANT_DEFAULTS})
        self.p = p
        self.m, self.D, self.rho = p["mass_kg"], p["prop_diameter_m"], p["air_density"]
        self.kv = p["kv_rpm_per_v"] * 2.0 * math.pi / 60.0
        self.omega_hover = 2.0 * math.pi * math.sqrt(self.m * G / 4.0 / (p["ct0"] * self.rho * self.D ** 4))

    def rotor(self, omega, v_ax):
        """(thrust N, torque Nm) of one rotor, rotor.cpp's rotor_force; arrays."""
        omega, v_ax = np.broadcast_arrays(np.asarray(omega, float), np.asarray(v_ax, float))
        n = np.maximum(omega, 1e-9) / (2.0 * math.pi)
        D, rho, p = self.D, self.rho, self.p
        t_static = p["ct0"] * rho * n * n * D ** 4
        v_h = np.sqrt(t_static / (2.0 * rho * math.pi * D * D / 4.0))
        v_ax = np.maximum(v_ax, -0.5 * v_h)
        j = v_ax / (n * D)
        thrust = t_static * _interp_x(j, _J, _CT)
        torque = p["cp0"] * _interp_x(j, _J, _CP) * rho * n * n * D ** 5 / (2.0 * math.pi)
        return np.where(omega > 0, thrust, 0.0), np.where(omega > 0, torque, 0.0)

    def solve_omega(self, duty, v_bus, v_ax=0.0):
        """The rotor speed at which the motor's torque (duty, bus voltage) balances the prop's: motor.cpp and plant.cpp."""
        duty, v_bus, v_ax = np.broadcast_arrays(np.asarray(duty, float), np.asarray(v_bus, float), np.asarray(v_ax, float))
        lo = np.zeros(duty.shape)
        hi = np.maximum(duty * v_bus * self.kv, 1e-6)
        R, i0, kt = self.p["winding_r_ohm"], self.p["no_load_a"], 1.0 / self.kv
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            i = (duty * v_bus - mid / self.kv) / R
            tm = kt * (i - i0 * np.tanh(mid / 10.0))
            _, q = self.rotor(mid, v_ax)
            up = tm > q
            lo = np.where(up, mid, lo)
            hi = np.where(up, hi, mid)
        return 0.5 * (lo + hi)

    def specific_force(self, duty, v_bus, vb):
        """Body specific force FRD (n,3) m/s^2 the plant makes at motor duty, loaded bus voltage and body velocity vb (n,3);
        and the rotor speed ratio omega / omega_hover. Thrust of four equal rotors, k_h's gain, rotor drag (plant.cpp)
        and body drag (aero.cpp); the rotors' hub velocity is the body's."""
        vb = np.asarray(vb, float)
        om = self.solve_omega(duty, v_bus, -vb[:, 2])
        thr, _ = self.rotor(om, -vb[:, 2])
        ratio = om / self.omega_hover
        p = self.p
        fz_up = 4.0 * thr / self.m + p["k_h"] * (vb[:, 0] ** 2 + vb[:, 1] ** 2) * ratio ** 2
        sp = np.linalg.norm(vb, axis=1)
        cd = 0.5 * self.rho * p["body_cda_m2"] / self.m
        fx = -ratio * p["drag_dx"] * vb[:, 0] - cd * sp * vb[:, 0]
        fy = -ratio * p["drag_dy"] * vb[:, 1] - cd * sp * vb[:, 1]
        fz = -fz_up - ratio * p["drag_dz"] * vb[:, 2] - cd * sp * vb[:, 2]
        return np.column_stack([fx, fy, fz]), ratio

    def hover_duty(self, v_bus=V_REF):
        """The duty that holds the hover at a fixed bus voltage."""
        d = np.linspace(0.05, 0.9, 1701)
        om = self.solve_omega(d, v_bus, 0.0)
        thr, _ = self.rotor(om, 0.0)
        return float(np.interp(self.m * G / 4.0, 4.0 * 0 + thr, d))

    def body_drag_force(self, vb):
        cd = 0.5 * self.rho * self.p["body_cda_m2"] / self.m
        sp = np.linalg.norm(vb, axis=1)
        return -cd * sp[:, None] * vb

    # the pack (battery.cpp): V = N U0(E) - R0 I - v1, v1' = (R1 I - v1) / tau1
    @staticmethod
    def cell_ocv(e):
        return 4.2 - 0.1102178 * e + 0.0103368 * e * e - 4.3778e-4 * e ** 3

    def energy_at_ocv(self, v):
        lo, hi = 0.0, 4.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.cell_ocv(mid) > v else (lo, mid)
        return 0.5 * (lo + hi)

    def pack_voltage(self, t, I, V, cells, rest_cell_v):
        """The plant's pack driven by the logged current: its terminal voltage at each sample. Starts at the cell voltage the
        log rests at."""
        p = self.p
        e = self.energy_at_ocv(rest_cell_v)
        v1 = 0.0
        out = np.empty(len(t))
        for k in range(len(t)):
            out[k] = cells * self.cell_ocv(e) - p["pack_r0_ohm"] * I[k] - v1
            if k + 1 < len(t):
                dt = t[k + 1] - t[k]
                a = math.exp(-dt / p["pack_tau1_s"])
                v1 = a * v1 + (1.0 - a) * p["pack_r1_ohm"] * I[k]
                e += V[k] * I[k] * dt / (cells * p["capacity_ah"] * 3600.0)
        return out


# ---------------------------------------------------------------------------------------------------------------
# the simulator's Betaflight throttle chain
# ---------------------------------------------------------------------------------------------------------------
def newest_dump(drone):
    for d in (drone, "gollum"):
        ds = sorted(glob.glob(os.path.join(REPO, "onboard", "fc_config", d, "*", "dump_all.txt")))
        if ds:
            return ds[-1], d
    return None, None


class FcChain:
    """stick throttle 0..1 -> motor duty, the way the simulator's Python plant does it for the newest dump."""

    def __init__(self, drone):
        self.note, self.level_limit = "", 55.0
        dump, used = newest_dump(drone)
        self.dump = dump
        u = np.linspace(0.0, 1.0, 1001)
        try:
            import yaml
            from types import SimpleNamespace
            sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))
            sys.path.insert(0, HERE)
            import bundle
            import plant as pm
            pf = yaml.safe_load(open(os.path.join(REPO, "tools", "ros2", "plant", "gollum.yaml"), encoding="utf-8"))
            text = open(dump, encoding="utf-8", errors="replace").read()
            g, p, r = bundle._dump_settings(text, 2)
            num = lambda d, key, where="": float(d[key])

            class _P:
                def get(self, key):
                    return {"MODEL_KQ": 0.0493, "MODEL_TAU_A": 0.05, "MODEL_DZ": 0.495}[key]

            own = bundle.plant_set(pf, "nominal", SimpleNamespace(thrust_map_exp=2.0, sim_drag=None), _P(), 20.0)
            af = dict(own, hover_throttle=0.215, v_ref=V_REF, v_exp=1.0, cells=6)
            axes = ("roll", "pitch", "yaw")
            fc = dict(level_limit_deg=num(p, "level_limit"), level_strength=num(p, "angle_level_strength"),
                      p=[num(p, f"p_{x}") for x in axes], i=[num(p, f"i_{x}") for x in axes], d=[num(p, f"d_min_{x}") for x in axes],
                      min_check=num(g, "min_check"), idle=num(g, "dshot_idle_value") / 10000.0,
                      yaw_rc_rate=num(r, "yaw_rc_rate"), yaw_srate=num(r, "yaw_srate"), yaw_expo=num(r, "yaw_expo"))
            fc.update(bundle.fc_terms(pf, "nominal", g, p, r, bundle._dump_features(text), num, "PID profile 2"))
            q = pm.QuadPlant(af, fc)
            self.duty = np.array([q.motor_output(float(x)) for x in u])
            self.level_limit = fc["level_limit_deg"]
            self.note = f"simulator's Betaflight chain on {os.path.relpath(dump, REPO)}"
        except Exception as e:                               # a degraded chain is said, never silent
            idle, mc = 0.055, 1050.0
            if dump:
                t = open(dump, encoding="utf-8", errors="replace").read()
                m1, m2 = re.search(r"set min_check = (\d+)", t), re.search(r"set dshot_idle_value = (\d+)", t)
                mc = float(m1.group(1)) if m1 else mc
                idle = float(m2.group(1)) / 10000.0 if m2 else idle
            self.duty = idle + (1 - idle) * np.clip((1000.0 + 1000.0 * u - mc) / (2000.0 - mc), 0, 1)
            self.note = f"DEGRADED: linear min_check/idle map ({type(e).__name__}: {e}); thrust-vs-throttle is only roughly right"
        self.u = u
        if used and used != drone:
            self.note += f"; {drone} has no FC dump here, {used}'s used"

    def duty_of(self, u):
        return np.interp(np.clip(u, 0.0, 1.0), self.u, self.duty)

    def stick_of(self, duty):
        return np.interp(duty, self.duty, self.u)


# ---------------------------------------------------------------------------------------------------------------
# the log
# ---------------------------------------------------------------------------------------------------------------
def _csv(dirpath, name):
    import pandas as pd
    p = os.path.join(dirpath, name)
    if not os.path.exists(p) or os.path.getsize(p) == 0:
        return None
    try:
        df = pd.read_csv(p)
    except Exception:
        return None
    return df if len(df) else None


def find_csv_dir(path, scratch):
    """path: a run folder, a csv/ folder or a flight.aigplog; returns (run_dir, csv_dir)."""
    if os.path.isfile(path):
        path = os.path.dirname(os.path.abspath(path))
    path = os.path.abspath(path)
    for c in (os.path.join(path, "csv"), path):
        if os.path.exists(os.path.join(c, "fc_imu.csv")) and os.path.exists(os.path.join(c, "fc_attitude.csv")):
            return (os.path.dirname(c) if os.path.basename(c) == "csv" else c), c
    log = os.path.join(path, "flight.aigplog")
    if os.path.exists(log):
        out = os.path.join(scratch, os.path.basename(path), "csv")
        os.makedirs(out, exist_ok=True)
        subprocess.run([sys.executable, "-s", os.path.join(REPO, "onboard", "export_aigplog.py"), log, "--out", out],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        if os.path.exists(os.path.join(out, "fc_imu.csv")):
            return path, out
    raise SystemExit(f"plant_compare: {path} holds no flight.aigplog or csv/ export with fc_imu.csv")


def drone_of(run_dir):
    """the run's drone: its bundle.json (the ROS 2 graph), else meta.json's args (the Python program's runs), else a drone's name in its path. Never a guess:
    another drone's FC dump would give wrong numbers without a word"""
    for f, get in (("bundle.json", lambda m: m.get("drone")), ("meta.json", lambda m: (m.get("args") or {}).get("drone"))):
        try:
            d = get(json.load(open(os.path.join(run_dir, f), encoding="utf-8")))
        except (OSError, ValueError):
            continue
        if d:
            return str(d)
    known = set(os.listdir(os.path.join(REPO, "onboard", "fc_config"))) | {"frodo", "bilbo"}
    for part in reversed(os.path.normpath(run_dir).split(os.sep)):
        for d in sorted(known):
            if part == d or part.startswith(d + "_"):
                return d
    raise SystemExit(f"plant_compare: which drone flew {run_dir}? No bundle.json or meta.json says, and no drone is named in its path: --drone NAME")


def rot(roll, pitch, yaw):
    """body FRD -> world NED, ZYX, rad arrays: (N,3,3)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    R = np.empty((len(roll), 3, 3))
    R[:, 0, 0] = cy * cp; R[:, 0, 1] = cy * sp * sr - sy * cr; R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp; R[:, 1, 1] = sy * sp * sr + cy * cr; R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp; R[:, 2, 1] = cp * sr; R[:, 2, 2] = cp * cr
    return R


TRACK_PLACES = (os.path.join("vision_replay", "replay_vision_track.csv"),       # tools/sysid/piloted_velocity.py (PQ2)
                os.path.join("replay_v2_step1", "replay_vision_track.csv"),     # PQ1's replay skill (2026-10-16)
                "replay_vision_track.csv")


def load_run(path, scratch, track=None, max_fix_age_s=None, drone=None):
    """One run's records. Its velocity: the board's est.csv, else a vision replay track (`track`, else the first of TRACK_PLACES in
    the run folder). A track with a fix_age_s column (piloted_velocity.py) is trusted only within max_fix_age_s of an accepted gate
    fix: past it the filter's velocity is the IMU's own integral, which says nothing about drag (sig set to inf there)."""
    run_dir, c = find_csv_dir(path, scratch)
    r = dict(name=os.path.basename(run_dir.rstrip("/\\")), dir=run_dir, drone=drone or drone_of(run_dir))
    imu, att, rc = _csv(c, "fc_imu.csv"), _csv(c, "fc_attitude.csv"), _csv(c, "fc_rc.csv")
    cmd, est, batt, st = _csv(c, "cmd.csv"), _csv(c, "est.csv"), _csv(c, "fc_battery.csv"), _csv(c, "fc_status.csv")
    if imu is None or len(imu) < 100:
        raise SystemExit(f"plant_compare: {r['name']} has no IMU")
    col = lambda df, *names: next(df[n].to_numpy(float) for n in names if n in df.columns)      # the two exporters' names
    ax, ay, az = (col(imu, a, b) for a, b in (("ax", "acc_x"), ("ay", "acc_y"), ("az", "acc_z")))
    gx, gy, gz = (col(imu, a, b) for a, b in (("gx", "gyro_x"), ("gy", "gyro_y"), ("gz", "gyro_z")))
    r["imu"] = dict(t=imu["t_mono_s"].to_numpy(float), f=np.column_stack([ax, -ay, -az]) * G / 512.0,
                    w=np.column_stack([gx, -gy, -gz]) / 16.4)
    if att is not None:
        r["att"] = dict(t=att["t_mono_s"].to_numpy(float), roll=att["roll_deg"].to_numpy(float), pitch=att["pitch_deg"].to_numpy(float))
    r["cmd_source"] = None
    if cmd is not None and "throttle" in cmd.columns and "stick_r" in cmd.columns:
        ov = cmd["override"].to_numpy(float) if "override" in cmd.columns else np.ones(len(cmd))
        if np.mean(ov > 0.5) > 0.2 and np.max(cmd["throttle"].to_numpy(float)) > 0.1:
            r["cmd"] = dict(t=cmd["t_mono_s"].to_numpy(float), r=cmd["stick_r"].to_numpy(float), p=cmd["stick_p"].to_numpy(float),
                            y=cmd["stick_y"].to_numpy(float), u=cmd["throttle"].to_numpy(float), override=ov)
            r["cmd_source"] = "cmd.csv (the board's own commands)"
    if "cmd" not in r and rc is not None:
        fn = [rc[f"fn{i}"].to_numpy(float) for i in range(4)] if "fn0" in rc.columns else             [rc[c].to_numpy(float) for c in ("roll_us", "pitch_us", "yaw_us", "throttle_us")]
        r["cmd"] = dict(t=rc["t_mono_s"].to_numpy(float), r=(fn[0] - 1500) / 500.0, p=(fn[1] - 1500) / 500.0,
                        y=(fn[2] - 1500) / 500.0, u=(fn[3] - 1000) / 1000.0, override=np.ones(len(rc)))
        r["cmd_source"] = "fc_rc.csv (what the FC was given)"
    if "cmd" not in r:
        raise SystemExit(f"plant_compare: {r['name']} has neither cmd.csv nor fc_rc.csv")
    if batt is not None and len(batt) > 5:
        r["batt"] = dict(t=batt["t_mono_s"].to_numpy(float), V=col(batt, "voltage_v"), A=col(batt, "amps", "current_a"))
    if st is not None and "armed" in st.columns:
        mcol = next((n for n in ("mode_flags", "flight_mode_flags") if n in st.columns), None)     # the stack's / sysid_logger's
        r["armed"] = dict(t=st["t_mono_s"].to_numpy(float), a=st["armed"].to_numpy(float),
                          mode=st[mcol].to_numpy(float) if mcol else None)
    r["est_source"] = None
    if est is not None and len(est) > 50 and "vx" in est.columns and track is None:
        r["est"] = dict(t=est["t_mono_s"].to_numpy(float), v=est[["vx", "vy", "vz"]].to_numpy(float),
                        roll=est["roll_deg"].to_numpy(float), pitch=est["pitch_deg"].to_numpy(float), yaw=est["yaw_deg"].to_numpy(float),
                        h=-est["pz"].to_numpy(float), sig=est["sig_p"].to_numpy(float) if "sig_p" in est.columns else None)
        r["est_source"] = "est.csv (the board's ESKF)"
    else:
        if track is not None and not os.path.exists(track):
            raise SystemExit(f"plant_compare: no track {track}")
        tr = track or next((q for q in (os.path.join(run_dir, x) for x in TRACK_PLACES) if os.path.exists(q)), None)
        d = _csv(os.path.dirname(os.path.abspath(tr)), os.path.basename(tr)) if tr else None
        if d is not None and "v_n" in d.columns:
            if "sig_p" in d.columns:
                sig = d["sig_p"].to_numpy(float)
            elif "sig_n" in d.columns:
                sig = np.maximum(d["sig_n"].to_numpy(float), d["sig_e"].to_numpy(float))
            else:
                sig = None
            if sig is not None and "fix_age_s" in d.columns and max_fix_age_s is not None:
                sig = np.where(d["fix_age_s"].to_numpy(float) <= max_fix_age_s, sig, np.inf)    # NaN (no fix yet) is not <=: inf
            r["est"] = dict(t=d["t_mono_s"].to_numpy(float), v=d[["v_n", "v_e", "v_d"]].to_numpy(float), roll=d["roll_deg"].to_numpy(float),
                            pitch=d["pitch_deg"].to_numpy(float), yaw=d["yaw_deg"].to_numpy(float),
                            h=-d["p_d"].to_numpy(float) if "p_d" in d.columns else None, sig=sig)
            r["est_source"] = "vision replay track (%s%s)" % (os.path.relpath(tr, run_dir) if track is None else os.path.abspath(tr),
                                                               ", trusted within %g s of a gate fix" % max_fix_age_s
                                                               if "fix_age_s" in d.columns and max_fix_age_s is not None else "")
    return r


def mode_of(r, forced):
    if forced != "auto":
        return forced
    a = r.get("armed")
    if a is not None and a["mode"] is not None:
        m = a["mode"].astype(np.int64)
        on = a["a"] > 0.5
        if on.any():
            return "angle" if np.mean(((m[on] >> 1) & 1) == 1) > 0.5 else "rate"
    return "angle"


# ---------------------------------------------------------------------------------------------------------------
# features on a 0.1 s grid
# ---------------------------------------------------------------------------------------------------------------
def bin_means(t, x, tg):
    """Means of x in the bins centred on tg (width BIN_S); NaN where a bin is empty."""
    idx = np.floor((t - (tg[0] - BIN_S / 2)) / BIN_S).astype(int)
    ok = (idx >= 0) & (idx < len(tg))
    n = np.bincount(idx[ok], minlength=len(tg))
    out = np.full((len(tg),) + x.shape[1:], np.nan)
    if x.ndim == 1:
        s = np.bincount(idx[ok], weights=x[ok], minlength=len(tg))
        out[n > 0] = s[n > 0] / n[n > 0]
    else:
        for j in range(x.shape[1]):
            s = np.bincount(idx[ok], weights=x[ok, j], minlength=len(tg))
            out[n > 0, j] = s[n > 0] / n[n > 0]
    return out


def lag(t, x, tau):
    from scipy.signal import lfilter
    if tau <= 0:
        return x
    dt = float(np.median(np.diff(t)))
    al = dt / (tau + dt)
    return lfilter([al], [1.0, -(1.0 - al)], x - x[0]) + x[0]


def features(r, plant, fc, args):
    """One run's bins: measured and plant-predicted motion on a 0.1 s grid, the airborne mask and the segments' labels."""
    imu, cmd = r["imu"], r["cmd"]
    t0, t1 = max(imu["t"][0], cmd["t"][0]), min(imu["t"][-1], cmd["t"][-1])
    tg = np.arange(t0 + 0.05, t1, BIN_S)
    f = bin_means(imu["t"], imu["f"], tg)
    w = bin_means(imu["t"], imu["w"], tg)
    # the throttle's path to the thrust: the FC's input delayed and lagged by the motor
    u_raw = lag(cmd["t"], np.interp(cmd["t"] - args.thrust_delay_s, cmd["t"], cmd["u"]), plant.p.get("motor_tau_s", 0.05))
    u = np.interp(tg, cmd["t"], u_raw)
    duty = fc.duty_of(u)
    nanv = np.full(len(tg), np.nan)
    V = np.interp(tg, r["batt"]["t"], r["batt"]["V"]) if "batt" in r else np.full(len(tg), args.assume_v)
    I = np.interp(tg, r["batt"]["t"], r["batt"]["A"]) if "batt" in r else nanv.copy()
    armed = np.interp(tg, r["armed"]["t"], r["armed"]["a"]) > 0.5 if "armed" in r else np.ones(len(tg), bool)
    est = r.get("est")
    d = dict(t=tg, f=f, w=w, u=u, duty=duty, V=V, I=I, run=r["name"], v_known="batt" in r)
    if est is not None:
        v = np.column_stack([np.interp(tg, est["t"], est["v"][:, k]) for k in range(3)])
        ang = np.column_stack([np.interp(tg, est["t"], est[k]) for k in ("roll", "pitch")])
        yaw = np.degrees(np.unwrap(np.radians(est["yaw"])))
        yaw = np.interp(tg, est["t"], yaw)
        h = np.interp(tg, est["t"], est["h"]) if est.get("h") is not None else nanv.copy()
        sig = np.interp(tg, est["t"], est["sig"]) if est.get("sig") is not None else np.zeros(len(tg))
        in_est = (tg >= est["t"][0]) & (tg <= est["t"][-1])
        R = rot(np.radians(ang[:, 0]), np.radians(ang[:, 1]), np.radians(yaw))
        vb = np.einsum("nji,nj->ni", R, v)
        d.update(v=v, vb=vb, R=R, h=h, sig=sig, speed=np.hypot(v[:, 0], v[:, 1]),
                 tilt=np.degrees(np.arccos(np.clip(np.cos(np.radians(ang[:, 0])) * np.cos(np.radians(ang[:, 1])), -1, 1))))
        trusted = in_est & (sig <= args.sigma_max) & (h > args.min_height) & (h < 8.0)
    else:
        a = r["att"]
        ro, pi_ = np.interp(tg, a["t"], a["roll"]), np.interp(tg, a["t"], a["pitch"])
        d.update(tilt=np.degrees(np.arccos(np.clip(np.cos(np.radians(ro)) * np.cos(np.radians(pi_)), -1, 1))))
        trusted = np.zeros(len(tg), bool)
        d["h"], d["speed"] = nanv.copy(), nanv.copy()
    fn = np.linalg.norm(f, axis=1) / G
    bad = ~np.isfinite(fn) | (fn > args.impact_g)
    k = int(round(0.5 / BIN_S))
    bad = np.convolve(bad.astype(float), np.ones(2 * k + 1), mode="same") > 0
    air = armed & (u > 0.12) & np.isfinite(fn) & ~bad & (d["tilt"] < 75.0) & (fn > 0.5)
    if est is not None:
        air &= np.isfinite(d["h"]) & (d["h"] > args.min_height)
    d.update(air=air, trusted=trusted & air)
    d["blk"] = np.floor(np.arange(len(tg)) / 50).astype(int)
    return d


# ---------------------------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------------------------
def boot(stat, blocks, n=200, seed=1):
    """Block bootstrap: stat(idx) over bin indices resampled by whole blocks; returns (value, sd)."""
    idx_all = np.arange(len(blocks))
    if len(idx_all) < 10:
        return stat(idx_all), float("nan")
    ub = np.unique(blocks)
    groups = [idx_all[blocks == b] for b in ub]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        v = stat(np.concatenate([groups[i] for i in pick]))
        if np.isfinite(v):
            vals.append(v)
    return stat(idx_all), (float(np.std(vals)) if len(vals) > 5 else float("nan"))


def cat(Fs, key):
    return np.concatenate([F[key] for F in Fs])


def predict(F, plant):
    """The plant's body specific force for every bin that has a velocity."""
    pred = np.full((len(F["t"]), 3), np.nan)
    ratio = np.full(len(F["t"]), np.nan)
    if "vb" in F:
        m = np.isfinite(F["duty"]) & np.isfinite(F["V"]) & np.isfinite(F["vb"]).all(axis=1)
        if m.any():
            p_, r_ = plant.specific_force(F["duty"][m], F["V"][m], F["vb"][m])
            pred[m], ratio[m] = p_, r_
    F["pred"], F["ratio_pred"] = pred, ratio
    return F


def drag_rows(Fs, plant):
    """Rows of (force, regressor, speed, group, block) for the horizontal axes of trusted bins, the plant's body drag taken out
    (it is not identifiable below ~3 m/s, aero.hpp), the rotor-drag regressor ratio x v_body with the MEASURED ratio
    sqrt(|f_z| / g)."""
    rows = []
    for gi, F in enumerate(Fs):
        if "vb" not in F:
            continue
        m = F["trusted"] & np.isfinite(F["f"]).all(axis=1)
        if not m.any():
            continue
        ratio = np.sqrt(np.clip(np.abs(F["f"][m, 2]) / G, 0.3, 4.0))
        bd = plant.body_drag_force(F["vb"][m])
        for ax in (0, 1):
            rows.append(dict(f=F["f"][m, ax] - bd[:, ax], x=ratio * F["vb"][m, ax], speed=F["speed"][m], grp=np.full(m.sum(), gi * 2 + ax),
                             blk=F["blk"][m] + 1000 * gi + 100000 * ax, ax=np.full(m.sum(), ax), tilt=F["tilt"][m]))
    if not rows:
        return None
    return {k: np.concatenate([r_[k] for r_ in rows]) for k in rows[0]}


def drag_fit(Rw, idx, thr):
    """(c_all, c_hi, offsets): f = -c x + off per group; c_all on every row, c_hi on rows with speed >= thr using those offsets."""
    g, x, f = Rw["grp"][idx], Rw["x"][idx], Rw["f"][idx]
    ug = np.unique(g)
    xm = np.zeros(len(x)); fm = np.zeros(len(x))
    for u_ in ug:
        s = g == u_
        xm[s], fm[s] = x[s].mean(), f[s].mean()
    xd, fd = x - xm, f - fm
    den = float(np.sum(xd * xd))
    c_all = -float(np.sum(xd * fd)) / den if den > 1e-9 else float("nan")
    off = fm + c_all * xm
    r = f - off
    return c_all, r, off


def c_in(Rw, idx, lo, hi):
    c_all, r, _ = drag_fit(Rw, idx, 0)
    s = (Rw["speed"][idx] >= lo) & (Rw["speed"][idx] < hi)
    x = Rw["x"][idx][s]
    den = float(np.sum(x * x))
    return -float(np.sum(r[s] * x)) / den if den > 1e-9 and s.sum() >= 5 else float("nan")


def attitude_fits(F, r, mode, fc):
    """Per 8 s chunk of airborne command history: dead time, lag and gain, stick -> attitude (ANGLE) or stick -> gyro rate (RATE)."""
    from fit_gollum_plant import first_order_delay
    cmd = r["cmd"]
    res = {"roll": [], "pitch": []}
    t = cmd["t"]
    air_t = np.interp(t, F["t"], F["air"].astype(float)) > 0.5
    if "att" not in r and mode == "angle":
        return res
    for axis, key, att_key, gcol in (("roll", "r", "roll", 0), ("pitch", "p", "pitch", 1)):
        i = 0
        while i < len(t):
            if not air_t[i]:
                i += 1
                continue
            j = i
            while j < len(t) and air_t[j] and t[j] - t[i] < 8.0:
                j += 1
            if t[j - 1] - t[i] > 5.0 and np.all(cmd["override"][i:j] > 0.5):
                sl = slice(i, j)
                if mode == "angle":
                    target = cmd[key][sl] * fc.level_limit
                    y = np.interp(t[sl], r["att"]["t"], r["att"][att_key])
                    sd = float(np.std(target))
                    ok = sd > 1.0
                else:
                    target = cmd[key][sl]
                    y = np.interp(t[sl], r["imu"]["t"], r["imu"]["w"][:, gcol])
                    sd = float(np.std(target))
                    ok = sd > 0.03
                if ok:
                    rms, d_, tau, gain, trim = first_order_delay(t[sl], target, y)
                    res[axis].append(dict(span=[float(t[i]), float(t[j - 1])], rms=rms, delay=d_, tau=tau, gain=gain, std=sd))
            i = j
    return res


# ---------------------------------------------------------------------------------------------------------------
# the analysis of one or several runs
# ---------------------------------------------------------------------------------------------------------------
def flag(fit, se, ref, rel=0.05):
    """OFF when the fit differs from the plant by more than two sd AND more than rel x |plant|; WEAK when sd is a quarter of it."""
    if not np.isfinite(fit):
        return "no data"
    d = fit - ref
    if not np.isfinite(se) or se <= 0:
        return "off by %+.0f%%" % (100 * d / ref) if abs(d) > rel * abs(ref) else "ok"
    z = d / se
    if abs(d) > rel * abs(ref) and abs(z) > 2.0:
        return "OFF %+.0f%% (%.1f sd)" % (100 * d / ref, abs(z))
    if se > 0.25 * abs(ref):
        return "weak (sd %.0f%% of plant)" % (100 * se / abs(ref))
    return "ok (%+.0f%%, %.1f sd)" % (100 * d / ref, abs(z))


def segments(F, a_thr, min_bins=3):
    """Hard accel / brake / turn segments from the estimator's velocity: counts, seconds, the speed they happened at."""
    out = dict(accel=[], brake=[], turn=[])
    if "v" not in F:
        return out
    v = F["v"][:, :2]
    ok = F["trusted"]
    k = 3
    vs = np.column_stack([np.convolve(v[:, i], np.ones(k) / k, mode="same") for i in range(2)])
    a = np.gradient(vs, BIN_S, axis=0)
    sp = np.hypot(vs[:, 0], vs[:, 1])
    u_ = vs / np.maximum(sp, 1e-6)[:, None]
    at = np.sum(a * u_, axis=1)
    al = a[:, 0] * -u_[:, 1] + a[:, 1] * u_[:, 0]
    for name, cond in (("accel", ok & (sp > 0.5) & (at > a_thr)), ("brake", ok & (sp > 1.0) & (at < -a_thr)),
                       ("turn", ok & (sp > 1.0) & (np.abs(al) > a_thr))):
        i = 0
        while i < len(cond):
            if cond[i]:
                j = i
                while j < len(cond) and cond[j]:
                    j += 1
                if j - i >= min_bins:
                    out[name].append(dict(t=float(F["t"][i]), dur=(j - i) * BIN_S, speed_max=float(sp[i:j].max()),
                                          a_peak=float(np.max(np.abs(at[i:j] if name != "turn" else al[i:j])))))
                i = j
            else:
                i += 1
    return out


def analyse(Fs, runs, plant, fc, args, label):
    """Everything the summary and the plot need, for the runs in Fs."""
    for F in Fs:
        predict(F, plant)
    A = dict(label=label, runs=[F["run"] for F in Fs], v_known=[F["v_known"] for F in Fs],
             rc_src=all((r.get("cmd_source") or "").startswith("fc_rc") for r in runs))
    # ---- coverage ----------------------------------------------------------------------------------------
    trusted_speed = cat(Fs, "speed")[cat(Fs, "trusted")] if all("speed" in F for F in Fs) else np.array([])
    cov = dict(air_s=float(cat(Fs, "air").sum() * BIN_S), trusted_s=float(len(trusted_speed) * BIN_S))
    cov["speed_s"] = [float(np.sum((trusted_speed >= lo) & (trusted_speed < hi)) * BIN_S) for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:])]
    cov["speed_peak"] = float(trusted_speed.max()) if len(trusted_speed) else float("nan")
    cov["speed_p95"] = float(np.percentile(trusted_speed, 95)) if len(trusted_speed) else float("nan")
    air = cat(Fs, "air")
    tilt = cat(Fs, "tilt")[air]
    cov["tilt_peak"] = float(tilt.max()) if len(tilt) else float("nan")
    cov["tilt_p95"] = float(np.percentile(tilt, 95)) if len(tilt) else float("nan")
    cov["tilt_s"] = [float(np.sum((tilt >= lo) & (tilt < hi)) * BIN_S) for lo, hi in zip(TILT_EDGES[:-1], TILT_EDGES[1:])]
    Va = cat(Fs, "V")[air]
    Va = Va[np.isfinite(Va)]
    cov["V_range"] = [float(Va.min()), float(Va.max())] if len(Va) else None
    ua = cat(Fs, "u")[air]
    cov["u_range"] = [float(np.percentile(ua, 1)), float(np.percentile(ua, 99))] if len(ua) else None
    seg = {k: [] for k in ("accel", "brake", "turn")}
    for F in Fs:
        for k, v in segments(F, args.hard_accel).items():
            seg[k] += v
    cov["segments"] = {k: dict(n=len(v), s=float(sum(x["dur"] for x in v)), speed_max=float(max([x["speed_max"] for x in v], default=float("nan"))))
                       for k, v in seg.items()}
    A["cov"] = cov
    # ---- drag --------------------------------------------------------------------------------------------
    Rw = drag_rows(Fs, plant)
    A["drag"] = None
    if Rw is not None and len(Rw["f"]) > 40:
        blocks = Rw["blk"]
        n = len(Rw["f"])
        c_all, se_all = boot(lambda i: drag_fit(Rw, i, 0)[0], blocks)
        d = dict(c_all=c_all, se_all=se_all, plant=plant.p["drag_dx"], bins=[])
        thr = args.drag_speed
        hi_s = float(np.sum(Rw["speed"] >= thr) / 2 * BIN_S)
        used = thr
        if hi_s < args.min_fit_s:                          # not enough above the asked speed: say so, take the highest bin that has some
            for alt in (4.0, 2.0, 0.0):
                if alt < thr and float(np.sum(Rw["speed"] >= alt) / 2 * BIN_S) >= args.min_fit_s:
                    used = alt
                    break
        d["thr_asked"], d["thr_used"], d["s_above_asked"] = thr, used, hi_s
        d["c_hi"], d["se_hi"] = boot(lambda i: c_in(Rw, i, used, 1e9), blocks)
        for ax, nm in ((0, "forward"), (1, "lateral")):
            sel = Rw["ax"] == ax
            idx = np.where(sel)[0]
            if len(idx) > 40:
                _, r_, _ = drag_fit(Rw, np.arange(n), 0)
                s2 = sel & (Rw["speed"] >= used)
                x = Rw["x"][s2]
                d[nm] = (-float(np.sum(r_[s2] * x)) / float(np.sum(x * x)) if s2.sum() >= 5 else float("nan"))
        for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]):
            s = (Rw["speed"] >= lo) & (Rw["speed"] < hi)
            if s.sum() >= 10:
                v, se = boot(lambda i, lo=lo, hi=hi: c_in(Rw, i, lo, hi), blocks, n=100)
                d["bins"].append((lo, hi, float(s.sum() / 2 * BIN_S), v, se))
        _, r_, off = drag_fit(Rw, np.arange(n), 0)
        d["rows"], d["resid"] = Rw, r_
        A["drag"] = d
    # ---- thrust, hover throttle ----------------------------------------------------------------------------
    A["thrust"] = None
    fp = np.concatenate([F["pred"][:, 2] for F in Fs])
    fm = np.concatenate([F["f"][:, 2] for F in Fs])
    m = air & np.isfinite(fp) & np.isfinite(fm) & cat(Fs, "trusted")
    if m.sum() < 40:                                       # no velocity: predict at rest velocity (thrust curve only)
        fp2 = []
        for F in Fs:
            ok = np.isfinite(F["duty"]) & np.isfinite(F["V"])
            z = np.zeros((int(ok.sum()), 3))
            q = np.full(len(F["t"]), np.nan)
            if ok.any():
                q[ok] = plant.specific_force(F["duty"][ok], F["V"][ok], z)[0][:, 2]
            fp2.append(q)
        fp = np.concatenate(fp2)
        m = air & np.isfinite(fp) & np.isfinite(fm)
        A["thrust_note"] = "no usable velocity: thrust predicted at rest (no inflow, no k_h)"
    if m.sum() >= 40:
        a_, b_ = -fm[m] / G, -fp[m] / G                    # specific force up, in g
        blocks = np.concatenate([F["blk"] + 1000 * i for i, F in enumerate(Fs)])[m]
        k, kse = boot(lambda i: float(np.sum(a_[i] * b_[i]) / np.sum(b_[i] ** 2)), blocks)
        Vm = cat(Fs, "V")[m]
        um = cat(Fs, "u")[m]
        tm = cat(Fs, "tilt")[m]
        th = dict(k=k, se=kse, n_s=float(m.sum() * BIN_S), a=a_, b=b_, V=Vm, u=um, tilt=tm,
                  duty=cat(Fs, "duty")[m], rms=float(np.sqrt(np.mean((a_ - k * b_) ** 2))),
                  rms_plant=float(np.sqrt(np.mean((a_ - b_) ** 2))))
        hd = plant.hover_duty(V_REF)
        u_hover_plant = float(fc.stick_of(hd))
        # throttle at which thrust x k equals the weight at 23.2 V (static): the fitted hover throttle
        ds = np.linspace(0.1, 0.8, 1401)
        thr_g = -plant.specific_force(ds, np.full(len(ds), V_REF), np.zeros((len(ds), 3)))[0][:, 2] / G
        th["u_hover_plant"] = u_hover_plant
        f_u = lambda kk: float(fc.stick_of(float(np.interp(1.0, kk * thr_g, ds))))
        th["u_hover_fit"] = f_u(k)
        sds = [f_u(k + s * kse) for s in (-1, 1)] if np.isfinite(kse) else [float("nan")] * 2
        th["u_hover_se"] = abs(sds[1] - sds[0]) / 2
        # tilt x throttle table of the residual
        tab = []
        for tlo, thi in zip(TILT_EDGES[:-1], TILT_EDGES[1:]):
            row = []
            for ulo, uhi in ((0, 0.18), (0.18, 0.24), (0.24, 0.32), (0.32, 1.01)):
                s = (tm >= tlo) & (tm < thi) & (um >= ulo) & (um < uhi)
                row.append((float(np.mean(a_[s] / b_[s] - 1) * 100), int(s.sum())) if s.sum() >= 10 else None)
            tab.append(row)
        th["table"] = tab
        A["thrust"] = th
    # ---- battery ---------------------------------------------------------------------------------------------
    A["pack"] = None
    pk = []
    for F, r in zip(Fs, runs):
        if "batt" not in r:
            continue
        b = r["batt"]
        a_idx = np.where(np.interp(b["t"], F["t"], F["air"].astype(float)) > 0.5)[0]
        if len(a_idx) < 15:
            continue
        i0 = max(0, a_idx[0] - 1)
        pad = np.where((b["t"] < b["t"][i0]) & (b["A"] < 3.0))[0]
        rest = float(np.median(b["V"][pad[-50:]] + plant.p["pack_r0_ohm"] * b["A"][pad[-50:]])) / args.cells if len(pad) >= 10 else \
            float(b["V"][i0] + plant.p["pack_r0_ohm"] * b["A"][i0]) / args.cells
        vp = plant.pack_voltage(b["t"][i0:], b["A"][i0:], b["V"][i0:], args.cells, rest)
        m_ = np.isin(np.arange(len(b["t"]))[i0:], a_idx)
        pk.append(dict(t=b["t"][i0:][m_], V=b["V"][i0:][m_], Vp=vp[m_], A=b["A"][i0:][m_], run=F["run"]))
    if pk:
        V_ = np.concatenate([p_["V"] for p_ in pk]); Vp = np.concatenate([p_["Vp"] for p_ in pk]); I_ = np.concatenate([p_["A"] for p_ in pk])
        blk = np.concatenate([np.floor((p_["t"] - p_["t"][0]) / 5.0).astype(int) + 1000 * i for i, p_ in enumerate(pk)])

        def dR(i):
            x, y = I_[i], Vp[i] - V_[i]          # extra drop vs current
            xm_, ym_ = x.mean(), y.mean()
            den = np.sum((x - xm_) ** 2)
            return float(np.sum((x - xm_) * (y - ym_)) / den) if den > 1e-9 else float("nan")

        dr, dse = boot(dR, blk)
        A["pack"] = dict(rms=float(np.sqrt(np.mean((V_ - Vp) ** 2))), bias=float(np.mean(V_ - Vp)), dR=dr, dR_se=dse,
                         R_plant=plant.p["pack_r0_ohm"] + plant.p["pack_r1_ohm"], I_range=[float(np.percentile(I_, 2)), float(np.percentile(I_, 98))],
                         parts=pk)
    # ---- velocity replay over 1 s windows ---------------------------------------------------------------------
    A["replay"] = None
    wins = []
    for F in Fs:
        if "R" not in F:
            continue
        N = int(round(1.0 / BIN_S))
        ok = F["trusted"] & np.isfinite(F["pred"]).all(axis=1)
        for s0 in range(0, len(F["t"]) - N, N):
            sl = slice(s0, s0 + N + 1)
            if not ok[sl].all():
                continue
            fb = F["pred"][s0:s0 + N]
            aw = np.einsum("nij,nj->ni", F["R"][s0:s0 + N], fb) + np.array([0, 0, G])
            dv_pred = aw.sum(axis=0) * BIN_S
            dv_meas = F["v"][s0 + N] - F["v"][s0]
            e = dv_pred - dv_meas
            wins.append((float(F["speed"][sl].mean()), float(np.hypot(e[0], e[1])), float(e[2]), float(np.hypot(dv_meas[0], dv_meas[1]))))
    if wins:
        W = np.array(wins)
        A["replay"] = dict(W=W, rows=[(lo, hi, int(np.sum((W[:, 0] >= lo) & (W[:, 0] < hi))),
                                       float(np.sqrt(np.mean(W[(W[:, 0] >= lo) & (W[:, 0] < hi), 1] ** 2))) if np.any((W[:, 0] >= lo) & (W[:, 0] < hi)) else float("nan"))
                                      for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:])])
    # ---- attitude --------------------------------------------------------------------------------------------
    A["att"] = None
    mode = args.mode
    res = {"roll": [], "pitch": []}
    for F, r in zip(Fs, runs):
        mo = mode_of(r, args.mode)
        mode = mo
        out = attitude_fits(F, r, mo, fc)
        for k in res:
            res[k] += out[k]
    good = {k: [s for s in v if (s["rms"] < 1.5 if mode == "angle" else True)] for k, v in res.items()}
    A["att"] = dict(mode=mode, spans=res, good=good)
    A["att_pool"] = {}
    for k, v in good.items():
        if v:
            A["att_pool"][k] = {q: (float(np.median([s[q] for s in v])), float(np.percentile([s[q] for s in v], 10)),
                                    float(np.percentile([s[q] for s in v], 90))) for q in ("delay", "tau", "gain")}
            A["att_pool"][k]["n"] = len(v)
    return A


# ---------------------------------------------------------------------------------------------------------------
# the text
# ---------------------------------------------------------------------------------------------------------------
def verdicts(A, args):
    """(list of (item, verdict, why), list of missing things)."""
    cov = A["cov"]
    miss, v = [], []
    ss = cov["speed_s"]
    top_bin = [i for i, (lo, hi) in enumerate(zip(SPEED_EDGES[:-1], SPEED_EDGES[1:])) if lo < args.target_speed]
    thin = [f"{SPEED_EDGES[i]:.0f}-{SPEED_EDGES[i + 1]:.0f}" for i in top_bin if ss[i] < args.min_bin_s]
    cut = cov["speed_peak"]
    if not np.isfinite(cut):
        miss.append("no trusted velocity (no estimator track, or sigma_p > %.1f m): no drag, no speed coverage" % args.sigma_max)
    elif cut < args.target_speed:
        miss.append("no data above %.1f m/s (target %.0f m/s)" % (cut, args.target_speed))
    if thin and np.isfinite(cut):
        miss.append("under %.0f s in speed bins %s m/s" % (args.min_bin_s, ", ".join(thin)))
    s = cov["segments"]
    for nm, lab in (("brake", "braking"), ("accel", "hard acceleration"), ("turn", "hard turns")):
        sm = s[nm]["speed_max"]
        if s[nm]["n"] == 0:
            miss.append(f"no {lab} segments (|a| >= {args.hard_accel:.0f} m/s2 for 0.3 s)")
        elif sm < 0.7 * args.target_speed:
            miss.append(f"no {lab} above {sm:.0f} m/s (only {s[nm]['n']} segments, fastest at {sm:.1f} m/s)")
    if np.isfinite(cov["tilt_peak"]) and cov["tilt_peak"] < args.target_tilt:
        miss.append(f"peak tilt only {cov['tilt_peak']:.0f} deg (target {args.target_tilt:.0f}): no thrust-vs-tilt data above it")
    vr = cov["V_range"]
    if vr and vr[1] - vr[0] < args.min_v_range and all(A["v_known"]):
        miss.append(f"battery voltage only {vr[0]:.1f}-{vr[1]:.1f} V (span {vr[1] - vr[0]:.1f} V < {args.min_v_range:.1f}): sag and the voltage exponent are not separable")
    if cov["u_range"] and cov["u_range"][1] < 0.30:
        miss.append(f"throttle never above {cov['u_range'][1]:.2f}: thrust curve untested at high throttle")
    d = A["drag"]
    if d is None:
        v.append(("drag", "NOT ENOUGH", "no trusted horizontal motion"))
    else:
        hi_s = d["s_above_asked"]
        v.append(("drag", "ENOUGH" if hi_s >= args.min_fit_s else ("PARTIAL" if d["thr_used"] > 0 else "NOT ENOUGH"),
                  "%.0f s above %.0f m/s (needs %.0f s)" % (hi_s, d["thr_asked"], args.min_fit_s)))
    th = A["thrust"]
    if not all(F_known for F_known in A.get("v_known", [True])):
        miss.append("no battery record: loaded voltage assumed %.1f V, so thrust scale and hover throttle are uncertain" % args.assume_v)
    if th is None:
        v.append(("thrust / hover", "NOT ENOUGH", "no airborne bins with voltage"))
    else:
        ok = th["n_s"] >= 20 and (cov["u_range"][1] - cov["u_range"][0] > 0.04)
        v.append(("thrust / hover", "ENOUGH" if ok and cov["tilt_peak"] >= args.target_tilt and all(A["v_known"]) else ("PARTIAL" if ok else "NOT ENOUGH"),
                  "%.0f s airborne, throttle %.2f-%.2f, peak tilt %.0f deg" % (th["n_s"], cov["u_range"][0], cov["u_range"][1], cov["tilt_peak"])))
    pk = A["pack"]
    if pk is None:
        v.append(("battery sag", "NOT ENOUGH", "no usable battery record (none, or under 15 samples airborne)"))
    else:
        ir = pk["I_range"]
        v.append(("battery sag", "ENOUGH" if ir[1] - ir[0] > 15 and cov["V_range"][1] - cov["V_range"][0] >= args.min_v_range else "PARTIAL",
                  "current %.0f-%.0f A, voltage %.1f-%.1f V" % (ir[0], ir[1], cov["V_range"][0], cov["V_range"][1])))
    ap = A["att_pool"]
    if not ap:
        v.append(("attitude response", "NOT ENOUGH", "no 5 s span with the sticks moving"))
    else:
        n = min(x["n"] for x in ap.values())
        v.append(("attitude response", "ENOUGH" if n >= 3 else "PARTIAL", "%d spans (roll %d, pitch %d) with the sticks moving" %
                  (n, ap.get("roll", {}).get("n", 0), ap.get("pitch", {}).get("n", 0))))
    return v, miss


def text_summary(A, plant, fc, args, runs_info):
    L = []
    P = lambda s="": L.append(s)
    cov = A["cov"]
    P("=" * 100)
    P("PLANT vs FLIGHT: %s    (read-only: no plant file, sim default or log is written)" % A["label"])
    P("plant file: %s" % os.path.relpath(args.plant, REPO) if os.path.abspath(args.plant).startswith(REPO) else "plant file: %s" % args.plant)
    P("throttle chain: %s" % fc.note)
    for ri in runs_info:
        P("  %s (%s): commands %s; velocity %s" % (ri["name"], ri["drone"], ri["cmd_source"], ri["est_source"] or "NONE"))
        if ri["drone"] != "gollum":
            P("    NOTE: the plant file is Gollum's; %s has its own motors/gear/FC dump, so offsets here are airframe differences, not plant errors" % ri["drone"])
    P("=" * 100)
    P("COVERAGE  airborne %.0f s, with a trusted velocity %.0f s; peak speed %.1f m/s (p95 %.1f); peak tilt %.0f deg (p95 %.0f); throttle %s; V %s" % (
        cov["air_s"], cov["trusted_s"], cov["speed_peak"], cov["speed_p95"], cov["tilt_peak"], cov["tilt_p95"],
        "%.2f-%.2f" % tuple(cov["u_range"]) if cov["u_range"] else "n/a", "%.1f-%.1f" % tuple(cov["V_range"]) if cov["V_range"] else "n/a"))
    P("  seconds by speed (m/s): " + "  ".join("%g-%g: %.0f" % (lo, min(hi, 99), s) for (lo, hi), s in zip(zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]), cov["speed_s"]) if hi < 99 or s > 0))
    P("  seconds by tilt (deg):  " + "  ".join("%g-%g: %.0f" % (lo, hi, s) for (lo, hi), s in zip(zip(TILT_EDGES[:-1], TILT_EDGES[1:]), cov["tilt_s"])))
    P("  hard segments (>= %.0f m/s2, 0.3 s): " % args.hard_accel + "; ".join(
        "%s %d (%.0f s, fastest at %s m/s)" % (k, v["n"], v["s"], "%.1f" % v["speed_max"] if v["n"] else "-") for k, v in cov["segments"].items()))
    vd, miss = verdicts(A, args)
    P("FIT-WORTHY?")
    for item, verdict, why in vd:
        P("  %-18s %-10s %s" % (item, verdict, why))
    if miss:
        P("  MISSING:")
        for m in miss:
            P("    - " + m)
    P("-" * 100)
    P("PLANT vs FLIGHT  (fit +- block-bootstrap sd, statistical only; flag: OFF = more than 2 sd and 5 % from the plant file)")
    d = A["drag"]
    if d:
        thr = d["thr_used"]
        lab = "above %.0f m/s" % thr if thr > 0 else "all speeds"
        P("  drag d (rotor form, body drag held)   %.3f +- %.3f vs plant %.3f %s  [%s]" % (d["c_hi"], d["se_hi"], d["plant"], lab, flag(d["c_hi"], d["se_hi"], d["plant"])))
        if d["thr_used"] != d["thr_asked"]:
            P("      (asked above %.0f m/s: only %.0f s there, so %s)" % (d["thr_asked"], d["s_above_asked"], lab))
        P("      all speeds: %.3f +- %.3f [%s]; forward %.3f, lateral %.3f (%s)" % (
            d["c_all"], d["se_all"], flag(d["c_all"], d["se_all"], d["plant"]), d.get("forward", float("nan")), d.get("lateral", float("nan")), lab))
        P("      by speed bin (m/s: s, d +- sd, vs plant): " + "; ".join("%g-%g: %.0f s %.3f+-%.3f" % (lo, min(hi, 99), s, c, se) for lo, hi, s, c, se in d["bins"]))
    else:
        P("  drag: no trusted horizontal data")
    th = A["thrust"]
    if th:
        P("  thrust scale k (flight/plant, ct0 %.3f; sd floored at 0.02)  %.3f +- %.3f vs plant 1.000  [%s]; equivalent ct0 %.3f; rms %.3f g (plant as is %.3f g)" % (
            plant.p["ct0"], th["k"], th["se"], flag(th["k"], max(th["se"], 0.02), 1.0, 0.03), th["k"] * plant.p["ct0"], th["rms"], th["rms_plant"]))
        P("  hover throttle at %.1f V               %.3f +- %.3f vs plant %.3f  [%s]" % (
            V_REF, th["u_hover_fit"], th["u_hover_se"], th["u_hover_plant"], flag(th["u_hover_fit"], max(th["u_hover_se"], 0.005), th["u_hover_plant"], 0.03)))
        P("  thrust residual flight/plant - 1, % (rows tilt deg; cols throttle <.18 | .18-.24 | .24-.32 | >.32; n bins>=10):")
        for (tlo, thi), row in zip(zip(TILT_EDGES[:-1], TILT_EDGES[1:]), th["table"]):
            P("      %2g-%2g: " % (tlo, thi) + "  ".join(("%+6.1f" % c[0]) if c else "     -" for c in row))
        if A.get("thrust_note"):
            P("  " + A["thrust_note"])
    else:
        P("  thrust: not enough airborne data")
    pk = A["pack"]
    if pk:
        ir = pk["I_range"]
        fl = flag(pk["R_plant"] + pk["dR"], pk["dR_se"], pk["R_plant"], 0.15) if ir[1] - ir[0] >= 10 else "n/a: current span %.0f A < 10 A, R not separable from the open-circuit curve" % (ir[1] - ir[0])
        P("  pack sag: plant's pack driven by the logged current predicts V to rms %.2f V (bias %+.2f V); series R (R0+R1 + fitted extra) %.3f +- %.3f ohm vs plant R0+R1 %.3f  [%s]" % (
            pk["rms"], pk["bias"], pk["R_plant"] + pk["dR"], pk["dR_se"], pk["R_plant"], fl))
    rp = A["replay"]
    if rp:
        P("  1 s velocity replay, horizontal error m/s per s by speed: " + "; ".join("%g-%g: %.2f (%d)" % (lo, min(hi, 99), e, n) for lo, hi, n, e in rp["rows"] if n >= 3))
    ap = A["att_pool"]
    if ap:
        for k, q in ap.items():
            sd_ = SIM_ATT["delay_s"] - (0.04 if A["rc_src"] else 0.0)      # fc_rc.csv is after the board-to-FC transport (~0.04 s, run 0185)
            if A["att"]["mode"] == "angle":
                P("  attitude %-5s (ANGLE, %2d spans)       dead %.3f s (%.3f-%.3f), lag %.3f s (%.3f-%.3f), gain %.2f vs sim dead %.3f lag %.3f gain %.2f  [%s | %s]" % (
                    k, q["n"], *q["delay"], *q["tau"], q["gain"][0], sd_, SIM_ATT["tau_s"], SIM_ATT["gain"],
                    flag(q["delay"][0], max(0.015, (q["delay"][2] - q["delay"][1]) / 2.56), sd_, 0.1), flag(q["tau"][0], max(0.015, (q["tau"][2] - q["tau"][1]) / 2.56), SIM_ATT["tau_s"], 0.1)))
            else:
                P("  rate %-5s (RATE, %2d spans)           dead %.3f s, lag %.3f s, gain %.0f deg/s per unit stick (the plant has no rate loop: the sim's is Betaflight's)" % (
                    k, q["n"], q["delay"][0], q["tau"][0], abs(q["gain"][0])))
    else:
        P("  attitude: no span with the sticks moving")
    P("  NOT TESTABLE from a log: inertia (ixx..izz), yaw torque, arm length: kept [estimate] in the plant file")
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------------------------
# the plot sheet
# ---------------------------------------------------------------------------------------------------------------
def plot_sheet(A, plant, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(16.0, 6.0), dpi=100)
    fs = 7
    for a in axs.ravel():
        a.tick_params(labelsize=fs)
        a.grid(alpha=0.3)
    cov = A["cov"]
    d = A["drag"]
    ax = axs[0, 0]
    ax.set_title("drag: force vs speed (rotor form)", fontsize=fs + 1)
    if d:
        R = d["rows"]
        sp = R["speed"]
        top = 1.0
        for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]):
            s = (sp >= lo) & (sp < hi)
            if s.sum() >= 10:
                xm = float(np.mean(np.abs(R["x"][s])))
                fm = float(-np.mean(d["resid"][s] * np.sign(R["x"][s])))
                ax.errorbar(xm, fm, yerr=float(np.std(d["resid"][s]) / math.sqrt(s.sum() / 5.0)), fmt="o", color="C0", ms=3)
                top = max(top, xm)
        vv = np.linspace(0, top * 1.1, 20)
        ax.plot(vv, plant.p["drag_dx"] * vv, "k-", label="plant d=%.3f" % plant.p["drag_dx"])
        ax.plot(vv, d["c_all"] * vv, "C3--", label="flight d=%.3f" % d["c_all"])
        ax.legend(fontsize=fs - 1)
    ax.set_xlabel("|v body| x rotor ratio, m/s (bins by speed)", fontsize=fs); ax.set_ylabel("drag force m/s2", fontsize=fs)
    ax = axs[0, 1]
    ax.set_title("1 s replay: horizontal v error", fontsize=fs + 1)
    rp = A["replay"]
    if rp:
        ax.scatter(rp["W"][:, 0], rp["W"][:, 1], s=4, alpha=0.4)
        ax.plot([r_[0] / 2 + min(r_[1], 14) / 2 for r_ in rp["rows"] if r_[2] >= 3], [r_[3] for r_ in rp["rows"] if r_[2] >= 3], "r-o", ms=3, label="rms")
        ax.legend(fontsize=fs - 1)
    ax.set_xlabel("window mean speed m/s", fontsize=fs); ax.set_ylabel("|dv pred - meas| m/s", fontsize=fs)
    th = A["thrust"]
    ax = axs[0, 2]
    ax.set_title("thrust: flight vs plant (g up)", fontsize=fs + 1)
    if th:
        sc = ax.scatter(th["b"], th["a"], s=3, c=th["tilt"], cmap="viridis", vmin=0, vmax=45)
        lim = [0.2, max(2.2, float(np.percentile(th["a"], 99.5)))]
        ax.plot(lim, lim, "k-", label="plant")
        ax.plot(lim, [th["k"] * x for x in lim], "C3--", label="k=%.3f" % th["k"])
        ax.legend(fontsize=fs - 1)
        plt.colorbar(sc, ax=ax).ax.tick_params(labelsize=fs - 1)
    ax.set_xlabel("plant f_z/g", fontsize=fs); ax.set_ylabel("flight f_z/g", fontsize=fs)
    ax = axs[0, 3]
    ax.set_title("thrust residual vs tilt, by throttle", fontsize=fs + 1)
    if th:
        for (ulo, uhi), col in zip(((0, 0.18), (0.18, 0.24), (0.24, 0.32), (0.32, 1.01)), ("C0", "C1", "C2", "C3")):
            xs, ys = [], []
            for tlo, thi in zip(TILT_EDGES[:-1], TILT_EDGES[1:]):
                s = (th["tilt"] >= tlo) & (th["tilt"] < thi) & (th["u"] >= ulo) & (th["u"] < uhi)
                if s.sum() >= 10:
                    xs.append((tlo + min(thi, 50)) / 2)
                    ys.append(float(np.mean(th["a"][s] / th["b"][s] - 1) * 100))
            if xs:
                ax.plot(xs, ys, "-o", ms=3, color=col, label="u %.2f-%.2f" % (ulo, min(uhi, 1.0)))
        ax.axhline(0, color="k", lw=0.8)
        ax.legend(fontsize=fs - 1)
    ax.set_xlabel("tilt deg", fontsize=fs); ax.set_ylabel("flight/plant - 1 %", fontsize=fs)
    ax = axs[1, 0]
    ax.set_title("pack: logged V vs plant's pack", fontsize=fs + 1)
    if A["pack"]:
        for p_ in A["pack"]["parts"]:
            ax.plot(p_["t"] - p_["t"][0], p_["V"], "C0", lw=0.8)
            ax.plot(p_["t"] - p_["t"][0], p_["Vp"], "C3", lw=0.8)
        ax.legend(["logged", "plant"], fontsize=fs - 1)
    ax.set_xlabel("s airborne", fontsize=fs); ax.set_ylabel("V", fontsize=fs)
    ax = axs[1, 1]
    ax.set_title("attitude loop per 8 s span", fontsize=fs + 1)
    att = A["att"]
    for k, col in (("roll", "C0"), ("pitch", "C1")):
        sp_ = att["good"].get(k, [])
        if sp_:
            ax.scatter([s["delay"] for s in sp_], [s["tau"] for s in sp_], c=col, s=12, label=k)
    if att["mode"] == "angle":
        ax.plot([SIM_ATT["delay_s"]], [SIM_ATT["tau_s"]], "k*", ms=10, label="sim")
    ax.legend(fontsize=fs - 1)
    ax.set_xlabel("dead time s", fontsize=fs); ax.set_ylabel("lag s", fontsize=fs)
    ax = axs[1, 2]
    ax.set_title("coverage: seconds by speed", fontsize=fs + 1)
    labels = ["%g-%g" % (lo, hi) for lo, hi in zip(SPEED_EDGES[:-1], SPEED_EDGES[1:]) if hi < 99] + ["12+"]
    ax.bar(range(len(labels)), cov["speed_s"][:len(labels)], color="C0")
    ax.axhline(3.0, color="C3", ls="--", lw=0.8)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=fs - 1)
    ax.set_xlabel("m/s", fontsize=fs); ax.set_ylabel("s trusted", fontsize=fs)
    ax = axs[1, 3]
    ax.set_title("coverage: seconds by tilt", fontsize=fs + 1)
    labels = ["%g-%g" % (lo, hi) for lo, hi in zip(TILT_EDGES[:-1], TILT_EDGES[1:])]
    ax.bar(range(len(labels)), cov["tilt_s"], color="C2")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=fs - 1)
    ax.set_xlabel("deg", fontsize=fs); ax.set_ylabel("s airborne", fontsize=fs)
    fig.suptitle(A["label"] + "  (plant file never written)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (flight.aigplog + meta.json) or csv/ exports")
    ap.add_argument("--drone", default=None, help="whose FC dump the throttle chain is (default: the run's bundle.json, meta.json or path; "
                    "refused when none says)")
    ap.add_argument("--plant", default=DEFAULT_PLANT)
    ap.add_argument("--out", default=None, help="folder for summary.txt and plant_compare.png (default: print only, the PNG in the cwd)")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--mode", choices=("auto", "angle", "rate"), default="auto", help="the FC's mode (auto: the logged mode flags)")
    ap.add_argument("--drag-speed", type=float, default=6.0, help="the speed above which the drag is asked for (m/s)")
    ap.add_argument("--target-speed", type=float, default=10.0, help="the top speed the refit must cover (m/s)")
    ap.add_argument("--target-tilt", type=float, default=30.0, help="the tilt the refit must cover (deg)")
    ap.add_argument("--hard-accel", type=float, default=3.0, help="m/s2 along or across the velocity that makes a hard segment")
    ap.add_argument("--min-fit-s", type=float, default=8.0, help="seconds of data a fit needs")
    ap.add_argument("--min-bin-s", type=float, default=3.0)
    ap.add_argument("--min-v-range", type=float, default=1.5, help="pack voltage span (V) that separates sag from the thrust law")
    ap.add_argument("--sigma-max", type=float, default=0.5, help="estimator position sigma (m) above which its velocity is not used")
    ap.add_argument("--min-height", type=float, default=0.5, help="m: below it the ground effect is in the force")
    ap.add_argument("--impact-g", type=float, default=4.0)
    ap.add_argument("--thrust-delay-s", type=float, default=0.03, help="throttle to thrust dead time (the plant's motor lag is added)")
    ap.add_argument("--cells", type=int, default=6)
    ap.add_argument("--assume-v", type=float, default=V_REF, help="loaded pack voltage to assume where the log has no battery record")
    ap.add_argument("--json", default=None, help="also write the numbers to this file")
    ap.add_argument("--track", default=None, help="a vision replay track for the (single) run, in place of its est.csv or the track in "
                    "its folder (tools/sysid/piloted_velocity.py writes RUN/vision_replay/replay_vision_track.csv, found without this)")
    ap.add_argument("--max-fix-age", type=float, default=0.5, help="s: a track sample with a fix_age_s column is trusted only this soon "
                    "after an accepted gate fix (past it the velocity is the IMU's own integral)")
    args = ap.parse_args(argv)
    if not os.path.exists(args.plant):
        raise SystemExit(f"plant_compare: no plant file {args.plant}")
    pp = read_plant_file(args.plant)
    pp.setdefault("motor_tau_s", 0.05)
    plant = Plant(pp)
    plant.p["motor_tau_s"] = 0.05                   # the plant's motor lag (params.yaml MODEL_TAU_A); not a plant-file key
    scratch = tempfile.mkdtemp(prefix="plant_compare_")
    try:
        if args.track and len(args.runs) != 1:
            raise SystemExit("plant_compare: --track goes with one run")
        runs = [load_run(p, scratch, track=args.track, max_fix_age_s=args.max_fix_age, drone=args.drone) for p in args.runs]
        if len({r["drone"] for r in runs}) > 1:
            raise SystemExit("plant_compare: runs of different drones (" + ", ".join(f"{r['name']}: {r['drone']}" for r in runs) +
                             "): one FC dump is read for all of them, so give each drone's runs on their own")
        fc = FcChain(runs[0]["drone"])
        Fs = [features(r, plant, fc, args) for r in runs]
        info = [dict(name=r["name"], drone=r["drone"], cmd_source=r["cmd_source"], est_source=r["est_source"]) for r in runs]
        outs = []
        todo = [([F], [r], [i_], F["run"]) for F, r, i_ in zip(Fs, runs, info)]
        if len(runs) > 1:
            todo.append((Fs, runs, info, "POOLED " + " + ".join(r["name"] for r in runs)))
        results = []
        for fl, rl, il, label in todo:
            A = analyse(fl, rl, plant, fc, args, label)
            txt = text_summary(A, plant, fc, args, il)
            print(txt)
            outs.append(txt)
            results.append(A)
            if not args.no_plot:
                od = args.out or "."
                os.makedirs(od, exist_ok=True)
                png = os.path.join(od, "plant_compare_%s.png" % re.sub(r"[^A-Za-z0-9_.-]+", "_", label)[:60])
                plot_sheet(A, plant, png)
                print("plot sheet:", png)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8").write("\n\n".join(outs) + "\n")
        if args.json:
            def clean(o):
                if isinstance(o, dict):
                    return {k: clean(v) for k, v in o.items() if k not in ("rows", "resid", "W", "parts", "a", "b", "V", "u", "tilt", "duty")}
                if isinstance(o, (list, tuple)):
                    return [clean(x) for x in o]
                if isinstance(o, (np.floating, np.integer)):
                    return float(o)
                return o
            json.dump([clean(A) for A in results], open(args.json, "w"), indent=1, default=str)
    finally:
        import shutil
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
