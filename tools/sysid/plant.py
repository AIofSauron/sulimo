"""native/sim/quad_plant.cpp in Python, statement for statement, for the offline law bench
(tools/sim_racing/law_bench.py). SIMULATOR ONLY.

The ROS graph's rung 1 (sim_node + the C++ plant + the C++ guidance) is THE measurement; this copy
exists so the course law can be stepped against the same plant thousands of times faster than the
wall clock the graph runs on, with the delays and disturbances under the bench's control. It is
held to the C++ by test_sim_racing.py (`test_python_plant_matches_the_recorded_rung1`): rung 1's
recorded sticks, replayed through it from the recorded state, land within a few centimetres.

    P = QuadPlant(airframe, fc, gates, frame)       # dicts as the bundle's sim.plant / sim.gate
    P.reset((0, 0, -1.35), yaw=0.0, motors_at_hover=True)
    P.step(0.001, roll, pitch, yaw, throttle)       # sticks in [-1, 1], throttle in the stack's units

Units and frames are the C++'s: NED, FRD, SI, the quaternion body FRD to world NED (w, x, y, z).
"""
import math
import os
import sys

_FC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "flight_client")
if _FC not in sys.path:
    sys.path.insert(0, _FC)
from aigp.control import fc_throttle as _bft  # noqa: E402

G = 9.80665
RAD2DEG = 180.0 / math.pi
PTERM_SCALE, ITERM_SCALE, DTERM_SCALE = 0.032029, 0.244381, 0.000529
PID_MIXER_SCALING = 1000.0


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# Betaflight 4.4.3's throttle path: ONE copy, aigp.control.fc_throttle (moved there verbatim 2026-10-14 so that
# --course-law ohio's throttle_curve inverts this very function; the C++ is native/common/bf_throttle.hpp)
_cdiv, _lround, throttle_lut = _bft.cdiv, _bft.lround, _bft.throttle_lut


# the Betaflight 4.4.3 terms (quad_plant.hpp Betaflight), each off when the fc dict does not carry it: a bundle from
# before 2026-10-14 evening is the plant it was made for
FC_TERMS = (("throttle_curve", False), ("thr_mid", 50.0), ("thr_expo", 0.0), ("thrust_linear", 0.0), ("tpa_rate", 0.0),
            ("tpa_breakpoint", 1350.0), ("tpa_pd", False), ("airmode", False), ("airmode_start_pct", 25.0),
            ("dyn_idle_min_rpm", 0.0), ("dyn_idle_p", 50.0), ("dyn_idle_i", 50.0), ("dyn_idle_d", 50.0),
            ("dyn_idle_max_increase", 150.0))


# The effects beyond the Betaflight terms above (quad_plant.hpp Realism, 2026-10-16, ours): each its own switch, OFF unless the
# `realism` dict says so. A key not named here is an error (a typo would otherwise fly the default).
REALISM_TERMS = dict(
    rotor_drag=False, rotor_drag_exp=1.0, rotor_height_m=0.03,
    inflow=False, prop_radius_m=0.1016, air_density=1.2, blade_solidity=0.125, lift_slope=5.5, inflow_gain=1.0,
    vortex_ring_depth=0.15, inflow_min=0.3, inflow_max=1.6,
    ground_effect=False, ground_gain=1.0,
    spool=False, spool_down_ratio=1.8,
    rotor_inertia=False, rotor_inertia_kgm2=4.5e-5,
    rc_smoothing=False, rc_setpoint_hz=15.0, rc_throttle_hz=10.0,
    fc_filters=False, gyro_lpf1_hz=200.0, gyro_lpf2_hz=400.0, dterm_lpf1_min_hz=30.0, dterm_lpf1_max_hz=60.0,
    dterm_lpf1_expo=5.0, dterm_lpf2_hz=60.0,
    iterm_relax=False, iterm_relax_cutoff_hz=3.0, iterm_relax_threshold_dps=40.0,
    throttle_boost=False, boost_gain=0.5, boost_cutoff_hz=15.0)
REALISM_SWITCHES = ("rotor_drag", "inflow", "ground_effect", "spool", "rotor_inertia", "rc_smoothing", "fc_filters",
                    "iterm_relax", "throttle_boost")
PI = 3.14159265358979323846
PT3_SCALE = 1.961459          # 1 / sqrt(2^(1/3) - 1): Betaflight's PT3 gain scale


def pt1_gain(hz, dt):
    """A PT1 stage's gain at cutoff `hz` and step dt: 1 - exp(-2 pi hz dt), exact for the plant's 1 kHz step (Betaflight's
    dt / (RC + dt) is within 2 % of it at its own 4 kHz loop)."""
    return 1.0 - math.exp(-2.0 * PI * hz * dt)


def induced_velocity(v0, vc, vh):
    """quad_plant.cpp induced_velocity: Glauert's v sqrt(vh^2 + (vc + v)^2) = v0^2 by Newton from the vertical-climb root,
    Johnson's polynomial in the descent branch near the vertical, blended out between vh / v0 0.25 and 0.6."""
    v = -0.5 * vc + math.sqrt(0.25 * vc * vc + v0 * v0)
    for _ in range(8):
        a = vc + v
        sq = math.sqrt(vh * vh + a * a)
        g = v * sq - v0 * v0
        dg = sq + (v * a / sq if sq > 1e-12 else 0.0)
        if dg < 1e-9:
            break
        v = max(v - g / dg, 0.05 * v0)
    if vc >= 0.0:
        return v
    x = max(vc / v0, -2.0)
    poly = v0 * (1.0 - 1.125 * x - 1.372 * x * x - 1.718 * x * x * x - 0.655 * x * x * x * x)
    q = _clamp((vh / v0 - 0.25) / 0.35, 0.0, 1.0)
    w = q * q * (3.0 - 2.0 * q)
    return (1.0 - w) * poly + w * v


def rate_dps(x, rc_rate, srate, expo):
    """Betaflight's BETAFLIGHT rate curve (hover_controller.RateCurve.rate_dps)."""
    x = _clamp(float(x), -1.0, 1.0)
    ax = abs(x)
    ef = expo / 100.0
    xf = x * ax ** 3 * ef + x * (1.0 - ef)
    rc = rc_rate / 100.0
    if rc > 2.0:
        rc += 14.54 * (rc - 2.0)
    r = 200.0 * rc * xf
    if srate:
        r *= 1.0 / max(0.01, min(1.0, 1.0 - ax * srate / 100.0))
    return _clamp(r, -1998.0, 1998.0)


class QuadPlant:
    def __init__(self, af, fc, gates=(), frame=None, realism=None):
        self.af, self.fc = dict(af), dict(FC_TERMS, **fc)
        bad = sorted(set(realism or {}) - set(REALISM_TERMS))
        if bad:
            raise KeyError(f"plant: unknown realism key(s) {bad}")
        self.rl = dict(REALISM_TERMS, **(realism or {}))
        self.rl_any = any(self.rl[k] for k in REALISM_SWITCHES)
        self.frame = dict(frame or dict(outer=2.69875, inner=1.4986, depth=0.10))
        a = self.af
        self.I = (a["ixx"], a["iyy"], a["izz"])
        h = a["arm_m"] / math.sqrt(2.0)
        self.arm = ((h, h), (-h, h), (-h, -h), (h, -h))        # FR RR RL FL, body x/y
        self.spin = (1.0, -1.0, 1.0, -1.0)
        self.weight_n = a["mass_kg"] * G
        self.t_max = a["twr"] * self.weight_n / 4.0
        self.thr_lut = throttle_lut(self.fc["thr_mid"], self.fc["thr_expo"])
        self.o_hover = self.motor_output(a["hover_throttle"])
        self.gates = []
        for g in gates:
            ax = (g["axis"][0], g["axis"][1], 0.0)
            n = math.hypot(ax[0], ax[1])
            self.gates.append(dict(label=str(g["label"]), p=tuple(float(x) for x in g["p"]), axis=(ax[0] / n, ax[1] / n, 0.0)))
        self.att_bias = (0.0, 0.0)     # rad: the FC level off the truth (its own estimate), 0 = the C++
        self.reset((0.0, 0.0, 0.0), 0.0)

    def fc_throttle(self, throttle):
        return _bft.stick_to_mixer(throttle, self.fc, self.thr_lut)

    def tpa_factor(self, thr):
        fc = self.fc
        if fc["tpa_rate"] <= 0.0:
            return 1.0
        bp = (fc["tpa_breakpoint"] - 1000.0) / 1000.0
        rate = fc["tpa_rate"] / 100.0
        if thr > bp:
            if thr < 1.0:
                rate *= (thr - bp) / (1.0 - bp)
        else:
            rate = 0.0
        return 1.0 - rate

    def tl_compensate(self, throttle):
        return _bft.tl_compensate(throttle, self.fc["thrust_linear"])

    def tl_apply(self, x):
        return _bft.tl_apply(x, self.fc["thrust_linear"])

    def motor_output(self, throttle):
        return _bft.motor_output(throttle, self.fc, self.thr_lut)

    def reset(self, p, yaw, motors_at_hover=False, v=(0.0, 0.0, 0.0), q=None, w=(0.0, 0.0, 0.0), thrust=None,
              volts=None, used_ah=0.0):
        self.p = list(map(float, p))
        self.v = list(map(float, v))
        self.w = list(map(float, w))
        self.a = [0.0, 0.0, 0.0]
        self.q = list(q) if q is not None else [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
        self.thrust = list(thrust) if thrust is not None else [self.weight_n / 4.0 if motors_at_hover else 0.0] * 4
        self.iterm = [0.0, 0.0, 0.0]
        self.gyro_prev = [0.0, 0.0, 0.0]
        self.have_prev = False
        self.on_ground = self.p[2] >= 0.0
        self.amps = 0.0
        self.used_ah = float(used_ah)
        self.volts = self.af["cells"] * self.af["cell_v_rest"] if volts is None else float(volts)
        self.strike = ""
        self.airmode_active = False
        self.dyn_idle_i = 0.0
        self.prev_min_rps = 0.0
        self.rl_init = False
        self.pt3 = [[0.0, 0.0, 0.0] for _ in range(4)]
        self.boost_lpf = 0.0
        self.gyro_f = [[0.0, 0.0] for _ in range(3)]
        self.dterm_f = [[0.0, 0.0] for _ in range(3)]
        self.relax_lpf = [0.0, 0.0, 0.0]
        self.f_inflow = self.f_ground = self.w_ratio = 1.0
        omega_h = self.af.get("rpm_hover", 8000.0) * 2.0 * PI / 60.0
        self.omega_prev = [omega_h * math.sqrt(max(t, 0.0) / (self.weight_n / 4.0)) for t in self.thrust]

    def _pt3(self, ch, x, hz, dt):
        k = pt1_gain(hz * PT3_SCALE, dt)
        a = self.pt3[ch]
        a[0] += k * (x - a[0])
        a[1] += k * (a[0] - a[1])
        a[2] += k * (a[1] - a[2])
        return a[2]

    def R(self):
        w, x, y, z = self.q
        return ((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
                (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
                (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)))

    def rpy(self):
        R = self.R()
        return (math.atan2(R[2][1], R[2][2]), -math.asin(_clamp(R[2][0], -1.0, 1.0)), math.atan2(R[1][0], R[0][0]))

    def _fc(self, dt, sr, sp, sy, throttle, armed=True):
        fc = self.fc
        if not armed or self.strike:
            self.iterm = [0.0, 0.0, 0.0]
            self.have_prev = False
            self.airmode_active = False
            self.rl_init = False
            return [0.0] * 4
        rl = self.rl
        us = 1000.0 + 1000.0 * throttle
        thr = self.fc_throttle(throttle)
        first = not self.rl_init
        s_roll, s_pitch, s_yaw = sr, sp, sy
        if rl["rc_smoothing"]:
            if first:
                for c, x in enumerate((sr, sp, sy, thr)):
                    self.pt3[c] = [x, x, x]
            s_roll = self._pt3(0, sr, rl["rc_setpoint_hz"], dt)
            s_pitch = self._pt3(1, sp, rl["rc_setpoint_hz"], dt)
            s_yaw = self._pt3(2, sy, rl["rc_setpoint_hz"], dt)
            thr = _clamp(self._pt3(3, thr, rl["rc_throttle_hz"], dt), 0.0, 1.0)
        if rl["throttle_boost"]:
            if first:
                self.boost_lpf = thr
            self.boost_lpf += pt1_gain(rl["boost_cutoff_hz"], dt) * (thr - self.boost_lpf)
            thr = _clamp(thr + rl["boost_gain"] * (thr - self.boost_lpf), 0.0, 1.0)
        if fc["airmode"]:
            mincheck = _lround(fc["min_check"])
            rc = min(max(_lround(us), 1000), 2000)
            pct = min(max(_cdiv((rc - mincheck) * 100, 2000 - mincheck), 0), 100)
            if pct >= fc["airmode_start_pct"]:
                self.airmode_active = True
            if rc < mincheck and not self.airmode_active:
                self.iterm = [0.0, 0.0, 0.0]
        elif us < fc["min_check"] or self.on_ground:
            self.iterm = [0.0, 0.0, 0.0]
        tpa = self.tpa_factor(thr)
        roll, pitch, _ = self.rpy()
        roll, pitch = roll + self.att_bias[0], pitch + self.att_bias[1]
        lim, gain = fc["level_limit_deg"], fc["level_strength"] / 10.0
        roll_t = _clamp(s_roll * lim, -lim, lim)
        pitch_t = -_clamp(s_pitch * lim, -lim, lim)
        setp = ((roll_t - roll * RAD2DEG) * gain, (pitch_t - pitch * RAD2DEG) * gain,
                rate_dps(s_yaw, fc["yaw_rc_rate"], fc["yaw_srate"], fc["yaw_expo"]))
        u = [0.0, 0.0, 0.0]
        for k in range(3):
            gyro = self.w[k] * RAD2DEG
            if rl["fc_filters"]:
                gf = self.gyro_f[k]
                if first:
                    gf[0] = gf[1] = gyro
                gf[0] += pt1_gain(rl["gyro_lpf1_hz"], dt) * (gyro - gf[0])
                gf[1] += pt1_gain(rl["gyro_lpf2_hz"], dt) * (gf[0] - gf[1])
                gyro = gf[1]
            e = setp[k] - gyro
            P = fc["p"][k] * PTERM_SCALE * e * (tpa if fc["tpa_pd"] else 1.0)
            di = fc["i"][k] * ITERM_SCALE * e * dt
            if rl["iterm_relax"] and k < 2:
                if first:
                    self.relax_lpf[k] = setp[k]
                self.relax_lpf[k] += pt1_gain(rl["iterm_relax_cutoff_hz"], dt) * (setp[k] - self.relax_lpf[k])
                di *= max(0.0, 1.0 - abs(setp[k] - self.relax_lpf[k]) / rl["iterm_relax_threshold_dps"])
            self.iterm[k] = _clamp(self.iterm[k] + di, -400.0, 400.0)
            D = -fc["d"][k] * DTERM_SCALE * (gyro - self.gyro_prev[k]) / dt * tpa if self.have_prev else 0.0
            if rl["fc_filters"]:
                df = self.dterm_f[k]
                if first:
                    df[0] = df[1] = 0.0
                dg = (gyro - self.gyro_prev[k]) / dt if self.have_prev else 0.0
                dyn = _clamp(thr + thr * (1.0 - thr) * rl["dterm_lpf1_expo"] / 10.0, 0.0, 1.0)
                cut1 = rl["dterm_lpf1_min_hz"] + (rl["dterm_lpf1_max_hz"] - rl["dterm_lpf1_min_hz"]) * dyn
                df[0] += pt1_gain(cut1, dt) * (dg - df[0])
                df[1] += pt1_gain(rl["dterm_lpf2_hz"], dt) * (df[0] - df[1])
                D = -fc["d"][k] * DTERM_SCALE * df[1] * tpa
            self.gyro_prev[k] = gyro
            lk = 400.0 if k == 2 else 500.0
            u[k] = _clamp(P + self.iterm[k] + D, -lk, lk) / PID_MIXER_SCALING
        self.have_prev = True
        if self.rl_any:
            self.rl_init = True
        mix = [u[0] * (-1.0 if ay > 0 else 1.0) + u[1] * (1.0 if ax > 0 else -1.0) + u[2] * s
               for (ax, ay), s in zip(self.arm, self.spin)]
        af = self.af
        raise_ = 0.0
        if fc["dyn_idle_min_rpm"] > 0.0:
            max_inc = fc["dyn_idle_max_increase"] * 0.001 if self.airmode_active else 0.05
            min_rps = 1e9
            for m in range(4):
                min_rps = min(min_rps, af["rpm_hover"] / 60.0 * math.sqrt(max(self.thrust[m], 0.0) / (self.weight_n / 4.0)))
            err = fc["dyn_idle_min_rpm"] / 60.0 - min_rps
            min_rps = self.prev_min_rps + (800.0 * dt / 20.0) * (min_rps - self.prev_min_rps)
            dterm = (self.prev_min_rps - min_rps) * (fc["dyn_idle_d"] * 0.0000003 / dt)
            self.prev_min_rps = min_rps
            pterm = err * fc["dyn_idle_p"] * 0.00015
            err = max(-0.1, err)
            self.dyn_idle_i = _clamp(self.dyn_idle_i + err * fc["dyn_idle_i"] * 0.01 * dt, 0.0, max_inc)
            raise_ = _clamp(pterm + self.dyn_idle_i + dterm, 0.0, max_inc)
            thr = max(thr, 0.01)
        thr = self.tl_compensate(thr)
        if fc["airmode"]:
            mmax, mmin = 0.0, 0.0
            for x in mix:
                if x > mmax:
                    mmax = x
                elif x < mmin:
                    mmin = x
            norm = 1.0 / (mmax - mmin) if mmax - mmin > 1.0 else 1.0
            mix = [x * norm for x in mix]
            thr = _clamp(thr, -mmin * norm, 1.0 - mmax * norm)
        else:
            mmin, mmax = min(mix), max(mix)
            if mmax - mmin > 1.0:
                mix = [x / (mmax - mmin) for x in mix]
            elif thr > 0.5:
                thr = _clamp(thr, -mmin, 1.0 - mmax)
        vscale = (self.volts / af["v_ref"]) ** af["v_exp"] if af["v_ref"] > 0.0 else 1.0
        endpoints = fc["thrust_linear"] > 0.0 or fc["dyn_idle_min_rpm"] > 0.0
        low = 0.0 if fc["dyn_idle_min_rpm"] > 0.0 else fc["idle"]
        range_min = low + raise_ * (1.0 - low)
        out = []
        for m in range(4):
            if endpoints:
                o = _clamp(range_min + (1.0 - range_min) * self.tl_apply(thr + mix[m]), range_min, 1.0)
            else:
                o = fc["idle"] + (1.0 - fc["idle"]) * _clamp(thr + mix[m], 0.0, 1.0)
            t = self.weight_n / 4.0 * (max(o * vscale, 0.0) / self.o_hover) ** af["thrust_exp"]
            out.append(min(t, self.t_max))
        return out

    def step(self, dt, sr, sp, sy, throttle, armed=True, force_ned=(0.0, 0.0, 0.0)):
        """One step; `force_ned` an external specific force (m/s^2, a wind gust), 0 = the C++."""
        if dt <= 0.0:
            return
        af = self.af
        cmd = self._fc(dt, sr, sp, sy, throttle, armed)
        rl = self.rl
        if rl["spool"]:
            for m in range(4):
                sp_ = math.sqrt(max(self.thrust[m], 0.0))
                sc = math.sqrt(max(cmd[m], 0.0))
                tau_m = af["motor_tau_s"] if sc >= sp_ else af["motor_tau_s"] * rl["spool_down_ratio"]
                sp_ += (sc - sp_) * (1.0 - math.exp(-dt / tau_m))
                self.thrust[m] = sp_ * sp_
        else:
            k = 1.0 - math.exp(-dt / af["motor_tau_s"])
            for m in range(4):
                self.thrust[m] += (cmd[m] - self.thrust[m]) * k
        R = self.R()
        v = self.v
        vb = [R[0][i] * v[0] + R[1][i] * v[1] + R[2][i] * v[2] for i in range(3)]
        sh = math.hypot(vb[0], vb[1])
        w_each = self.weight_n / 4.0
        omega_h = af.get("rpm_hover", 8000.0) * 2.0 * PI / 60.0
        t_raw = 0.0
        for m in range(4):
            t_raw += self.thrust[m]
        te = list(self.thrust)
        self.f_inflow = self.f_ground = self.w_ratio = 1.0
        if rl["inflow"] or rl["ground_effect"]:
            t_each = t_raw / 4.0
            area = PI * rl["prop_radius_m"] * rl["prop_radius_m"]
            if t_each > 0.02 * w_each:
                v0 = math.sqrt(t_each / (2.0 * rl["air_density"] * area))
                if rl["inflow"]:
                    vc = -vb[2]
                    vi = induced_velocity(v0, vc, sh)
                    omega = omega_h * math.sqrt(t_each / w_each)
                    ct_h = w_each / (rl["air_density"] * area * (omega_h * rl["prop_radius_m"]) * (omega_h * rl["prop_radius_m"]))
                    sens = rl["inflow_gain"] * rl["blade_solidity"] * rl["lift_slope"] / (4.0 * ct_h)
                    f_full = -sens * (vi + vc - v0) / (omega * rl["prop_radius_m"])
                    f_lin = -sens * vc / (2.0 * omega * rl["prop_radius_m"])
                    f = _clamp(1.0 + f_full - f_lin, rl["inflow_min"], rl["inflow_max"])
                    if vc < 0.0:
                        x = vc / v0
                        r = sh / (0.5 * v0)
                        f *= 1.0 - rl["vortex_ring_depth"] * math.exp(-((x + 1.0) / 0.5) * ((x + 1.0) / 0.5)) * math.exp(-r * r)
                    self.f_inflow = f
                if rl["ground_effect"]:
                    total_ratio = 0.0
                    for m in range(4):
                        ax, ay = self.arm[m]
                        rz = R[2][0] * ax + R[2][1] * ay
                        h = max(-(self.p[2] + rz), 0.5 * rl["prop_radius_m"])
                        zeta = rl["prop_radius_m"] / (4.0 * h)
                        ratio = 1.0 / (1.0 - rl["ground_gain"] * zeta * zeta / (1.0 + (sh / v0) * (sh / v0)))
                        te[m] *= ratio
                        total_ratio += ratio
                    self.f_ground = total_ratio / 4.0
            for m in range(4):
                te[m] *= self.f_inflow
        total = 0.0
        total_eff = 0.0
        tx, ty, tz = -af["rot_damping"] * self.w[0], -af["rot_damping"] * self.w[1], -af["rot_damping"] * self.w[2]
        for m in range(4):
            t = self.thrust[m]
            total += t
            total_eff += te[m]
            ax, ay = self.arm[m]
            # arm x (0, 0, -t) = (ay * -t, -(ax * -t), 0)
            tx += -ay * te[m]
            ty += ax * te[m]
            tz += self.spin[m] * af["yaw_torque_m"] * t
        kl = af.get("drag_kl", 0.0)
        if rl["rotor_drag"]:
            mean = 0.0
            for m in range(4):
                mean += math.sqrt(max(self.thrust[m], 0.0) / w_each)
            self.w_ratio = mean / 4.0
            kl *= self.w_ratio ** rl["rotor_drag_exp"]
            tx += rl["rotor_height_m"] * (-af["mass_kg"] * kl * vb[1])
            ty += -rl["rotor_height_m"] * (-af["mass_kg"] * kl * vb[0])
        if rl["rotor_inertia"]:
            hz = 0.0
            for m in range(4):
                om = omega_h * math.sqrt(max(self.thrust[m], 0.0) / w_each)
                tz += self.spin[m] * rl["rotor_inertia_kgm2"] * (om - self.omega_prev[m]) / dt
                self.omega_prev[m] = om
                hz += -self.spin[m] * rl["rotor_inertia_kgm2"] * om
            tx += -self.w[1] * hz
            ty += self.w[0] * hz
        kh = kl + af["drag_kq"] * sh
        fb = (-kh * vb[0], -kh * vb[1], -af["drag_dz"] * vb[2] - total_eff / af["mass_kg"])
        self.a = [R[i][0] * fb[0] + R[i][1] * fb[1] + R[i][2] * fb[2] + (G if i == 2 else 0.0) + force_ned[i]
                  for i in range(3)]
        Ix, Iy, Iz = self.I
        w = self.w
        Iw = (Ix * w[0], Iy * w[1], Iz * w[2])
        cx = w[1] * Iw[2] - w[2] * Iw[1]
        cy = w[2] * Iw[0] - w[0] * Iw[2]
        cz = w[0] * Iw[1] - w[1] * Iw[0]
        w = [w[0] + (tx - cx) / Ix * dt, w[1] + (ty - cy) / Iy * dt, w[2] + (tz - cz) / Iz * dt]
        self.w = w
        th = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]) * dt
        if th > 0.0:
            n = th / dt
            s, c = math.sin(th / 2.0), math.cos(th / 2.0)
            bx, by, bz = w[0] / n * s, w[1] / n * s, w[2] / n * s
            qw, qx, qy, qz = self.q
            q = [qw * c - qx * bx - qy * by - qz * bz,
                 qw * bx + qx * c + qy * bz - qz * by,
                 qw * by - qx * bz + qy * c + qz * bx,
                 qw * bz + qx * by - qy * bx + qz * c]
            nq = math.sqrt(sum(x * x for x in q))
            self.q = [x / nq for x in q]
        self.v = [self.v[i] + self.a[i] * dt for i in range(3)]
        self.p = [self.p[i] + self.v[i] * dt for i in range(3)]
        if self.p[2] >= 0.0:
            self.p[2] = 0.0
            if self.v[2] >= 0.0:
                yaw = self.rpy()[2]
                self.v = [0.0, 0.0, 0.0]
                self.w = [0.0, 0.0, 0.0]
                self.a = [0.0, 0.0, 0.0]
                self.q = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
                self.on_ground = True
        else:
            self.on_ground = False
        if not self.on_ground and not self.strike:
            self._contact()
        self.amps = af["i_idle"] + (af["i_hover"] - af["i_idle"]) * (total / self.weight_n) ** 1.5 if armed else 0.0
        self.used_ah += self.amps * dt / 3600.0
        soc = _clamp(1.0 - self.used_ah / af["capacity_ah"], 0.0, 1.0)
        self.volts = af["cells"] * (af["cell_v_empty"] + (af["cell_v_rest"] - af["cell_v_empty"]) * soc) - self.amps * af["r_int"]

    def _contact(self):
        """The prop circle (a sphere) against the four members round each opening."""
        fr = self.frame
        r = self.af["radius_m"]
        for g in self.gates:
            gap = member_gap(self.p, g, fr)
            if gap is not None and gap[0] < r:
                sp = math.sqrt(sum(x * x for x in self.v))
                self.strike = f"gate {g['label']} {gap[1]} at {sp:.2f} m/s"
                return


def member_gap(p, g, fr):
    """(distance from p to the nearest of the gate's four members, its name), or None when p is
    farther than the frame's size from the opening. The members as quad_plant.cpp draws them."""
    rel = (p[0] - g["p"][0], p[1] - g["p"][1], p[2] - g["p"][2])
    if math.sqrt(sum(x * x for x in rel)) > fr["outer"] + 0.6:
        return None
    ax = g["axis"]
    up = (0.0, 0.0, -1.0)
    left = (up[1] * ax[2] - up[2] * ax[1], up[2] * ax[0] - up[0] * ax[2], up[0] * ax[1] - up[1] * ax[0])
    loc = (sum(rel[i] * ax[i] for i in range(3)), sum(rel[i] * left[i] for i in range(3)), sum(rel[i] * up[i] for i in range(3)))
    wm = (fr["outer"] - fr["inner"]) / 2.0
    off = fr["inner"] / 2.0 + wm / 2.0
    members = (("top bar", (0.0, 0.0, off), (fr["depth"] / 2, fr["outer"] / 2, wm / 2)),
               ("bottom bar", (0.0, 0.0, -off), (fr["depth"] / 2, fr["outer"] / 2, wm / 2)),
               ("left post", (0.0, off, 0.0), (fr["depth"] / 2, wm / 2, fr["inner"] / 2)),
               ("right post", (0.0, -off, 0.0), (fr["depth"] / 2, wm / 2, fr["inner"] / 2)))
    best = None
    for name, c, half in members:
        d = math.sqrt(sum(max(abs(loc[i] - c[i]) - half[i], 0.0) ** 2 for i in range(3)))
        if best is None or d < best[0]:
            best = (d, name)
    return best
