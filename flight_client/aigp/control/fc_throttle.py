"""Betaflight 4.4.3's throttle path, from the stick the stack sends to the motors' output, ONE copy: the sim
plant flies it forward (tools/sysid/plant.py QuadPlant.fc_throttle / tl_compensate / tl_apply /
motor_output call these) and --course-law ohio's term `throttle_curve` (2026-10-14; NOT flown) inverts it
(FcThrottlePath). The C++ is native/common/bf_throttle.hpp, which QuadPlant and the guidance's
ctl::FcThrottlePath both call; bit for bit against this (onboard/test_control_native.py).

The functions were moved here verbatim from plant.py (f0c989f, the plant's port of the 4.4.3 source), so
the plant's forward path is unchanged. The steps, each the plant's:

  1 the stick's microseconds, rounded to the integer the receiver sends    rc.c updateRcCommands
    (lround), from min_check up to 0..1000 in integer arithmetic           (FEATURE_3D off)
  2 the throttle curve: the 12-point table of thr_mid / thr_expo           rc.c initRcProcessing,
    (integer), interpolated in integers                                    rcLookupThrottle
  3 to 0..1: (rcCommand - 1000) / 1000                                      mixer.c calculateThrottleAnd-
                                                                             CurrentMotorEndpoints
  4 dynamic idle (dshot_bidir ON, dyn_idle_min_rpm > 0): at least 1 %, the  mixer.c; mixer_init.c
    motor range's bottom DSHOT_MIN_THROTTLE (else dshot_idle_value)          mixerInitProfile
  5 thrust_linear's collective compensation t / (1 + c (1 - t)^2),          pid.c pidCompensateThrust-
    c = TL - TL^2 / 2                                                       Linearization
  6 per motor (the collective alone here: nothing mixed in)                 pid.c pidApplyThrust-
    m (1 + (1 - m)^2 TL)                                                    Linearization
  7 onto the motor range: low + (1 - low) m

and, for the law only, 8: the motor's thrust ~ (output x V / v_ref)^n, n = --course-ohio-motor-exp (2.0
measured through this very path on Gollum's piloted flights 0077-0086 with the pack's sag, U[1.9, 2.1]:
tools/sysid/fit_thrust_chain.py, tools/ros2/plant/gollum.yaml fit.thrust_chain) and the voltage to the power 1
(hover_v_exp, measured: run 0090). Anchored at the measured hover, u_ref = --hover-throttle at v_ref =
--hover-v-ref, where the thrust is g, as the plant anchors its own; the voltage enters through the hover
throttle the guidance already holds, u_hover = u_ref (v_ref / V) (hover_controller.hover_throttle_at), so
T / g = (f(u) / f(u_ref) x u_ref / u_hover)^n, and no absolute thrust constant enters. (Scaling the STICK by
the voltage, as pq1's linear map does, is not the same once the path is curved.)

The forward map is a staircase (the receiver's integer microseconds): the inverse gives the least stick in
[lo, hi] whose output reaches the thrust asked, the bottom of that microsecond's step (0.2145 for the hover's
0.215: the same 1215 us). TPA (D only), AIRMODE (only when the mix saturates) and dynamic idle's raise (only
near its minimum rpm) leave the collective alone; they are the plant's, not the inverse's.
"""
import math
import re

G = 9.80665
THROTTLE_LOOKUP_LENGTH = 12          # rc.c


def _clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def cdiv(a, b):
    """C's integer division: truncates toward zero (Python's // floors)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def lround(x):
    """C's lround: half away from zero."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else -int(math.floor(-x + 0.5))


def throttle_lut(thr_mid, thr_expo):
    """rc.c initRcProcessing: the throttle curve's lookup table, us, in the FC's integer arithmetic."""
    mid, expo = lround(thr_mid), lround(thr_expo)
    lut = []
    for i in range(THROTTLE_LOOKUP_LENGTH):
        tmp = 10 * i - mid
        y = 1
        if tmp > 0:
            y = 100 - mid
        if tmp < 0:
            y = mid
        v = 10 * mid + cdiv(tmp * (100 - expo + cdiv(expo * (tmp * tmp), y * y)), 10)
        lut.append(1000 + cdiv(1000 * v, 1000))
    return tuple(lut)


def stick_to_mixer(throttle, fc, lut):
    """The mixer's throttle (0..1) for the stack's: min_check, then the throttle curve when it is on (plant.py
    QuadPlant.fc_throttle). `fc` carries min_check and throttle_curve; `lut` is throttle_lut's."""
    us = 1000.0 + 1000.0 * throttle
    if not fc["throttle_curve"]:
        return _clamp((us - fc["min_check"]) / (2000.0 - fc["min_check"]), 0.0, 1.0)
    mincheck = lround(fc["min_check"])
    rc = min(max(lround(us), mincheck), 2000)
    tmp = cdiv((rc - mincheck) * 1000, 2000 - mincheck)
    tmp2 = cdiv(tmp, 100)
    cmd = lut[tmp2] + cdiv((tmp - tmp2 * 100) * (lut[tmp2 + 1] - lut[tmp2]), 100)
    return _clamp((cmd - 1000) / 1000.0, 0.0, 1.0)


def tl_compensate(throttle, thrust_linear):
    """pid.c pidCompensateThrustLinearization: the collective lowered by what the per-motor boost adds."""
    if thrust_linear <= 0.0:
        return throttle
    tl = thrust_linear / 100.0
    c = tl - 0.5 * tl * tl
    r = 1.0 - throttle
    return throttle / (1.0 + c * r * r)


def tl_apply(x, thrust_linear):
    """pid.c pidApplyThrustLinearization: each motor's output raised most at the bottom of its range."""
    if thrust_linear <= 0.0 or x <= 0.0:
        return x
    r = 1.0 - x
    return x * (1.0 + r * r * (thrust_linear / 100.0))


def motor_output(throttle, fc, lut):
    """Betaflight's motor output for the stack's throttle with nothing mixed in (plant.py
    QuadPlant.motor_output): the collective. `fc` carries min_check, idle, throttle_curve, thrust_linear and
    dyn_idle_min_rpm (rpm; > 0 = dynamic idle on), the plant's own keys."""
    if not fc["throttle_curve"] and fc["thrust_linear"] <= 0.0 and fc["dyn_idle_min_rpm"] <= 0.0:
        us = 1000.0 + 1000.0 * throttle
        t = _clamp((us - fc["min_check"]) / (2000.0 - fc["min_check"]), 0.0, 1.0)
        return fc["idle"] + (1.0 - fc["idle"]) * t
    t = stick_to_mixer(throttle, fc, lut)
    if fc["dyn_idle_min_rpm"] > 0.0:
        t = max(t, 0.01)
    x = tl_apply(tl_compensate(t, fc["thrust_linear"]), fc["thrust_linear"])
    low = 0.0 if fc["dyn_idle_min_rpm"] > 0.0 else fc["idle"]
    return _clamp(low + (1.0 - low) * x, low, 1.0)


# the plant's fc keys the path reads (plant.py FC_TERMS / quad_plant.hpp Betaflight)
PATH_KEYS = ("min_check", "idle", "throttle_curve", "thr_mid", "thr_expo", "thrust_linear", "dyn_idle_min_rpm")


class FcThrottlePath:
    """motor_output with a motor thrust law, and its inverse for a specific thrust: what --course-law ohio's
    throttle_curve flies the collective through. Built once (PREFLIGHT, the bundle); nothing on it changes
    afterwards. The FC's numbers are the plant's fc keys (PATH_KEYS)."""

    def __init__(self, min_check, idle, throttle_curve, thr_mid, thr_expo, thrust_linear, dyn_idle_min_rpm, motor_exp,
                 hover_throttle, source=""):
        self.fc = dict(min_check=float(min_check), idle=float(idle), throttle_curve=bool(throttle_curve),
                       thr_mid=float(thr_mid), thr_expo=float(thr_expo), thrust_linear=float(thrust_linear),
                       dyn_idle_min_rpm=float(dyn_idle_min_rpm))
        self.motor_exp = float(motor_exp)
        if not (self.motor_exp > 0.0 and math.isfinite(self.motor_exp)):
            raise ValueError(f"FcThrottlePath: the motor's thrust exponent must be > 0, got {motor_exp!r}")
        if not 1000.0 <= self.fc["min_check"] < 2000.0:
            raise ValueError(f"FcThrottlePath: min_check {min_check} outside 1000..2000")
        self.table = throttle_lut(self.fc["thr_mid"], self.fc["thr_expo"])
        self.u_ref = float(hover_throttle)                  # the measured hover's stick at v_ref
        if not 0.0 < self.u_ref < 1.0:
            raise ValueError(f"FcThrottlePath: the hover throttle must be in (0, 1), got {hover_throttle!r}")
        self.f_ref = self.collective(self.u_ref)
        self.source = str(source)

    def as_dict(self):
        """What the bundle hands the C++ (guidance cfg `fc_throttle`)."""
        return dict(self.fc, motor_exp=self.motor_exp, hover_throttle=self.u_ref, source=self.source)

    def collective(self, u):
        """The stick fraction u -> the fraction of the motors' range they run at (motor_output)."""
        return motor_output(u, self.fc, self.table)

    def thrust_ratio(self, u, u_hover):
        """T / g at stick u with the battery where the hover throttle is u_hover."""
        return (self.collective(u) / self.f_ref * (self.u_ref / u_hover)) ** self.motor_exp

    def throttle_for(self, thrust_mps2, u_hover, lo, hi):
        """The least stick in [lo, hi] (the guidance's idle and max throttle) whose collective reaches
        f(u_ref) (T / g)^(1/n) u_hover / u_ref, by bisection (60 halvings; the map is monotonic)."""
        target = self.f_ref * (max(float(thrust_mps2), 0.0) / G) ** (1.0 / self.motor_exp) * (u_hover / self.u_ref)
        if self.collective(lo) >= target:
            return lo
        if self.collective(hi) <= target:
            return hi
        a, b = lo, hi
        for _ in range(60):
            m = 0.5 * (a + b)
            if self.collective(m) < target:
                a = m
            else:
                b = m
        return b


def _dump_sections(text):
    """`dump all` text -> (global settings, {pid profile: settings}, {rate profile: settings}, the active
    pid profile, the active rate profile): the `profile N` / `rateprofile N` blocks, and the selection the
    dump restores at its end (`# restore original profile selection`)."""
    glob, prof, rate = {}, {}, {}
    cur = glob
    active_p = active_r = None
    restoring = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# restore original profile selection"):
            restoring = True
            continue
        m = re.match(r"^(profile|rateprofile) (\d+)$", s)
        if m:
            n = int(m.group(2))
            if restoring:
                if m.group(1) == "profile":
                    active_p = n
                else:
                    active_r = n
            cur = (prof if m.group(1) == "profile" else rate).setdefault(n, {})
            continue
        m = re.match(r"^set (\S+) = (.*)$", s)
        if m:
            cur[m.group(1)] = m.group(2).strip()
    return glob, prof, rate, active_p, active_r


def from_dump(text, motor_exp, hover_throttle, pid_profile=None, rate_profile=None, source=""):
    """FcThrottlePath from a Betaflight `dump all`, the numbers the plant's bundle reads for the same terms
    (tools/ros2/bundle.py fc_terms; test_ohio_law checks the two agree): min_check and dshot_idle_value,
    thr_mid and thr_expo of the active rate profile, thrust_linear and dyn_idle_min_rpm (x 100, rpm; only
    with dshot_bidir ON) of the PID profile (--pid-profile, else the dump's active one). Raises KeyError
    naming the setting a dump lacks."""
    glob, prof, rate, active_p, active_r = _dump_sections(text)
    p = prof.get(active_p if pid_profile is None else int(pid_profile), {})
    r = rate.get(active_r if rate_profile is None else int(rate_profile), {})

    def need(d, key, where):
        if key not in d:
            raise KeyError(f"the FC dump has no `set {key}` in {where}")
        return float(d[key])
    bidir = glob.get("dshot_bidir", "OFF").upper() == "ON"
    return FcThrottlePath(min_check=need(glob, "min_check", "the global settings"),
                          idle=need(glob, "dshot_idle_value", "the global settings") / 10000.0,
                          throttle_curve=True,
                          thr_mid=need(r, "thr_mid", "the rate profile"),
                          thr_expo=need(r, "thr_expo", "the rate profile"),
                          thrust_linear=need(p, "thrust_linear", "the PID profile"),
                          dyn_idle_min_rpm=need(p, "dyn_idle_min_rpm", "the PID profile") * 100.0 if bidir else 0.0,
                          motor_exp=motor_exp, hover_throttle=hover_throttle, source=source)
