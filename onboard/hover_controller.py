#!/usr/bin/env python3
"""Hover control law for a Betaflight quad in ACRO: body rates commanded.

A pure module -- no I/O, no phases, no arming. `start_sequence.py --law hover`
runs it (that file owns the sequence, the watchdogs and the log); this one is
the arithmetic between a state estimate and the four sticks:

    position (NED)  ->  horizontal acceleration  ->  roll/pitch reference
    attitude        ->  body-rate command         ->  stick through the FC's rate curve
    altitude        ->  throttle (tilt-compensated)

"Zero gyroscopic velocity and acceleration" is enforced three ways, in the order
the demand is formed:

  1. The attitude reference is the fixed hover attitude (level plus the small
     tilt the position loop asks for), slewed at `tilt_slew`, so the rate
     feed-forward is small and continuous; at the set point it is exactly zero.
  2. The rate demand is  w_cmd = w_ff + Kp*(att_ref - att) - Kd*w_meas : the
     -Kd*w_meas term damps every measured body rate toward zero on top of
     Betaflight's own rate loop, including rates the FC produced by itself
     (overshoot, gusts). w_meas is the bias-corrected gyro.
  3. The rate demand is slew-limited to `ang_accel_max` (a bound on the
     commanded angular acceleration) and low-passed (`rate_tau`) before it is
     turned into a stick, so no tick can ask the FC for a step in rate.

Position hold on an IMU-only estimate drifts within seconds (METHOD 4), so the
loop is deliberately weak -- error clamped at `pos_err_max`, tilt at `tilt_max`
-- and `hold="velocity"` or `"level"` switch the position term off.

Frames: world NED, body FRD (METHOD 3.4); roll, pitch, yaw aerospace ZYX.
Betaflight sticks: roll right = +p, pitch forward (nose down) = -q, yaw right
(clockwise from above) = +r; bench-measured `stick_signs` multiply that. The
stick for a rate is the exact inverse of the FC's BETAFLIGHT rate curve
(`RateCurve`, one per axis, from `decode_rc_tuning(MSP_RC_TUNING)`; this FC:
rc_rate 55/55/57, super rate 75/75/70, expo 0, full stick 440 deg/s).

    ctl = HoverController(HoverGains(hover_throttle=0.38), decode_rc_tuning(reply))
    ctl.reset(throttle_now); ctl.set_reference(p[:2], yaw)          # at engage
    out = ctl.step(dt, p, v, roll, pitch, yaw, w_body, z_up, vz_up, z_ref_up, vz_ref_up)
    roll_stick, pitch_stick, yaw_stick = out["sticks"]; throttle = out["throttle"]

Two ways to fly a horizontal circle at constant height, both handing `step()`
the reference's velocity and acceleration as feed-forward (`v_ref_ne`,
`a_ff_ne`) so the loops above only correct error:

  `CircleFollower`  -- path following. The reference is the drone's own
     projection onto the circle, so the position error is purely cross-track,
     and the speed profile advances with the drone's progress, never with a
     clock. If the drone is held back or pushed, the reference stays beside it.
     The one to fly.
  `CircleReference` -- trajectory tracking: the reference point runs on a
     clock (`at(t)`), whether the drone keeps up or not. Open loop with
     `hold="level"` (no position estimate needed), and the yardstick the
     follower is tested against.

Slow and small is the point: 1 m radius at 0.5 m/s banks 1.5 deg and laps in
13 s -- IMU-only drift grows with time, not distance (METHOD 4).

Where the circle lies is `centre_bearing`: the centre one radius from the start
point along that bearing off the nose (+pi/2 right, -pi/2 left, pi behind, 0
ahead); by default on the side of the turn, so the first motion is straight
ahead. On the gate anchor the position comes from one gate in front of the
drone, so the lap has to keep it in the camera: `circle_landmark_view` gives the
range and the azimuth off the nose of a landmark from every point of the lap,
and start_sequence.py checks them against the camera's field before it flies
one -- a circle behind the pad keeps a gate 4.4 m ahead within 17 deg, one
beside it swings it out to 42 deg.

`test_hover_controller.py` closes the loop on a toy rigid body.
"""
import math
import os
import struct
import sys

import numpy as np

# This module has always relied on its importer having flight_client on the
# path (gate_hold.py does the same for map_fusion). It now needs aigp from
# there, so it puts it on itself rather than inheriting that fragility: one
# caller that forgot would be an ImportError on the board, at PREFLIGHT.
_FC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flight_client")
if os.path.isdir(_FC) and _FC not in sys.path:
    sys.path.append(_FC)

from aigp.control import Controller                           # noqa: E402
from aigp.control.kernels import rate_shape, tilt_from_accel   # noqa: E402

G = 9.80665
RC_RATE_INCREMENTAL = 14.54          # fc/rc.c applyBetaflightRates
SETPOINT_RATE_LIMIT = 1998.0


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ============================================================ rate curve ===
class RateCurve:
    """One axis of Betaflight's BETAFLIGHT-type rate profile: stick -> deg/s and back.

    rc_rate, srate, expo are the raw u8 values MSP_RC_TUNING / the CLI report
    (55, 75, 0 here). Transcribed from fc/rc.c applyBetaflightRates. ACTUAL and
    QUICK rates are not implemented; the FC dump has rates_type = BETAFLIGHT.
    """

    def __init__(self, rc_rate=55, srate=75, expo=0, rate_limit=SETPOINT_RATE_LIMIT):
        self.rc_rate, self.srate, self.expo = rc_rate, srate, expo
        self.rate_limit = min(float(rate_limit), SETPOINT_RATE_LIMIT)

    def rate_dps(self, x):
        x = clamp(float(x), -1.0, 1.0)
        ax = abs(x)
        ef = self.expo / 100.0
        xf = x * ax ** 3 * ef + x * (1.0 - ef)
        rc = self.rc_rate / 100.0
        if rc > 2.0:
            rc += RC_RATE_INCREMENTAL * (rc - 2.0)
        r = 200.0 * rc * xf
        if self.srate:
            r *= 1.0 / max(0.01, min(1.0, 1.0 - ax * self.srate / 100.0))
        return clamp(r, -self.rate_limit, self.rate_limit)

    def max_rate_dps(self):
        return self.rate_dps(1.0)

    def stick_for_rate(self, dps):
        """Deflection in [-1, 1] whose rate_dps() is `dps`: closed form with expo 0,
        bisection otherwise (the curve is odd and monotone)."""
        want = abs(float(dps))
        if want >= self.max_rate_dps():
            x = 1.0
        elif self.expo == 0:
            rc = self.rc_rate / 100.0
            if rc > 2.0:
                rc += RC_RATE_INCREMENTAL * (rc - 2.0)
            x = want / (200.0 * rc + want * self.srate / 100.0)   # r = 200 rc x / (1 - x s)
        else:
            lo, hi = 0.0, 1.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if self.rate_dps(mid) < want:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < 1e-6:
                    break
            x = 0.5 * (lo + hi)
        return -x if dps < 0 else x


def decode_rc_tuning(p):
    """MSP_RC_TUNING (BF 4.x) -> RateCurve per axis (roll, pitch, yaw)."""
    if len(p) < 14:
        raise ValueError(f"MSP_RC_TUNING reply too short ({len(p)} bytes)")
    rc_rate = [p[0], p[12], p[11]]
    expo = [p[1], p[13], p[10]]
    srate = [p[2], p[3], p[4]]
    limits = [SETPOINT_RATE_LIMIT] * 3
    if len(p) >= 22:
        limits = list(struct.unpack_from("<3H", p, 16))
    if len(p) >= 23 and p[22] != 0:
        raise ValueError(f"rates_type {p[22]} is not BETAFLIGHT (0); RateCurve does not implement it")
    if min(rc_rate) == 0:
        raise ValueError(f"rc_rate {rc_rate} has a zero axis: a stick could not command any rate")
    return tuple(RateCurve(rc_rate[i], srate[i], expo[i], limits[i]) for i in range(3))


# ============================================================ plant layer =
class RateSticks:
    """Body rates (FRD, rad/s) -> Betaflight ACRO sticks in [-1, 1], through the exact
    inverse of each axis's rate curve. Betaflight's stick convention is roll right
    = +p, pitch forward (nose down) = -q, yaw right (clockwise from above) = +r;
    `stick_signs` are the bench-measured corrections on top (METHOD 6.5)."""

    def __init__(self, curves, stick_signs=(1.0, 1.0, 1.0)):
        self.curves = curves                   # (roll, pitch, yaw) RateCurve
        self.stick_signs = tuple(float(x) for x in stick_signs)

    def sticks(self, w_frd):
        wd = np.degrees(np.asarray(w_frd, float))
        return (self.stick_signs[0] * self.curves[0].stick_for_rate(wd[0]),
                self.stick_signs[1] * self.curves[1].stick_for_rate(-wd[1]),   # stick forward = nose down = -q
                self.stick_signs[2] * self.curves[2].stick_for_rate(wd[2]))


def thrust_to_throttle(thrust_mps2, hover_throttle, idle=0.06, max_throttle=0.6, exp=1.0):
    """Specific thrust (m/s^2 along body -z) -> throttle fraction, by the one-number
    thrust map a = g * u / hover_throttle -- the only map available before the
    logged hovers fit a better one (TODO 3, "Throttle-to-thrust map").

    `exp` (--course-thrust-exp, 2026-10-14): a = g (u / hover_throttle)^exp, inverted. 1 is the
    linear map above, bit for bit, and what every flight has flown; 2 is the airframe's own
    (--thrust-map-exp, measured on Frodo 0023, the simulator's quadcopter). They agree at the
    hover and part with the thrust: at the 1.56 g a level 50 deg bank needs, the linear map
    asks the motors for 2.42 g."""
    if exp == 1.0:
        return clamp(hover_throttle * float(thrust_mps2) / G, idle, max_throttle)
    return clamp(hover_throttle * (max(float(thrust_mps2), 0.0) / G) ** (1.0 / exp), idle, max_throttle)


def hover_throttle_at(v_bat, u_ref, v_ref, exp=1.0, lo=0.8, hi=1.25):
    """The hover throttle at loaded battery voltage `v_bat`: u_ref * (v_ref / v_bat)^exp,
    clamped to [lo, hi] x u_ref. Motor speed goes as voltage x duty and thrust as speed^2,
    so the duty that holds the weight goes as 1 / V_loaded (exp 1); (u_ref, v_ref) is one
    measured hover of this airframe under load (Gollum, run 0090: 0.236 at 23.19 V, 19 A).
    No reading (None, NaN, <= 0) or no reference (v_ref <= 0) gives u_ref."""
    if v_ref is None or v_ref <= 0.0 or v_bat is None or not v_bat > 0.0:
        return float(u_ref)
    return clamp(float(u_ref) * (float(v_ref) / float(v_bat)) ** float(exp), lo * u_ref, hi * u_ref)


def alt_gains_from(omega, zeta, hover_throttle, thrust_map_exp=2.0):
    """(alt_kp, alt_kd, alt_ki) -- throttle per m, per m/s, per m*s -- for a vertical loop
    with natural frequency `omega` (rad/s) and damping ratio `zeta`, on an airframe that
    hovers at `hover_throttle` with thrust proportional to throttle**thrust_map_exp.

    The loop asks for an acceleration a = omega^2 * ez + 2 zeta omega * evz; what that costs
    in throttle depends on the airframe: the thrust slope at hover is exp * g / h (m/s^2 per
    unit throttle), so a costs a * h / (exp * g). The same 0.08/m that was ~1 rad/s at the
    sim's 0.38 was 2.7 rad/s at Frodo's 0.22, and undamped without a D term (run 0023,
    2026-09-18, GATE_HOLD_FLIGHT.md 7b): expressing the gains this way keeps the response
    the same on every airframe once its hover throttle is known. exp 2 is the measured map
    (thrust ~ rpm^2, rpm ~ throttle; 0023's four segments fit 0.21-0.23 with it against
    0.18-0.27 with a linear one). ki = kp * omega / 8: an integral time of 8 / omega, slow
    enough not to shape the response, fast enough to take out a hover-throttle error."""
    s = float(hover_throttle) / (float(thrust_map_exp) * G)
    return omega ** 2 * s, 2.0 * zeta * omega * s, omega ** 3 / 8.0 * s


# ============================================================ references ==
CENTRE_BEARINGS = {"right": math.pi / 2.0, "left": -math.pi / 2.0, "back": math.pi, "front": 0.0}


def circle_centre(p0, yaw0, radius, direction, centre_bearing=None):
    """Where the circle's centre is: `radius` from p0 along `centre_bearing` (rad off the
    nose: +pi/2 right, -pi/2 left, pi behind, 0 ahead; CENTRE_BEARINGS by name). None
    puts it on the side of the turn -- right of a right turn (direction +1, clockwise
    from above), left of a left one -- so the first motion is straight ahead. Behind,
    a right turn starts by moving right; ahead, left."""
    b = float(direction) * math.pi / 2.0 if centre_bearing is None else float(centre_bearing)
    return np.asarray(p0, float)[:2] + float(radius) * np.array([math.cos(yaw0 + b), math.sin(yaw0 + b)])


def circle_landmark_view(circle, p_lm_ne, n=360):
    """A landmark as seen from round the circle: for `n` points along the lap (in the
    travel direction from the start), the horizontal range to the landmark and its
    azimuth off the nose (rad, +right) under the circle's yaw mode. Pure geometry --
    start_sequence.py puts the camera's field and the detector's range window against
    it before flying a circle on the gate anchor.

    Returns dict(theta, range_h, az) as arrays of `n`."""
    p_lm = np.asarray(p_lm_ne, float)[:2]
    th = circle.theta0 + circle.dir * np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    pts = circle.centre[None, :] + circle.R * np.stack([np.cos(th), np.sin(th)], axis=1)
    d = p_lm[None, :] - pts
    range_h = np.hypot(d[:, 0], d[:, 1])
    bearing = np.arctan2(d[:, 1], d[:, 0])
    if circle.yaw_mode == "tangent":
        yaw = np.arctan2(circle.dir * np.cos(th), -circle.dir * np.sin(th))      # t_hat = dir * [-sin, cos]
    elif circle.yaw_mode == "centre":
        yaw = np.arctan2(-np.sin(th), -np.cos(th))
    else:
        yaw = np.full(len(th), circle.yaw0)
    az = (bearing - yaw + np.pi) % (2.0 * np.pi) - np.pi
    return {"theta": th, "range_h": range_h, "az": az}


class CircleReference:
    """A horizontal circle at constant height, flown from a hover point.

    The drone starts ON the circle: the centre is `radius` away along
    `centre_bearing` (circle_centre; by default to its right for direction=+1, a
    right turn, clockwise seen from above, or left for -1, so the first motion is
    straight ahead). The angle flown follows a trapezoidal rate
    profile (ramps of `ramp_s` at each end, cruise at `speed`/`radius` between)
    and ends after `laps` turns back at the start, so nothing steps: velocity
    starts and ends at zero, and the centripetal feed-forward with it.

    Yaw: "fixed" holds `yaw0` (no yaw rate at all -- the loop translates the
    drone round the circle), "tangent" points the nose along the velocity, and
    "centre" points it at the centre.

    `at(t)` -> dict(p_ref, v_ref, a_ff, yaw_ref, theta, speed, done).
    """

    def __init__(self, p0, yaw0, radius, speed, laps=1.0, direction=+1, ramp_s=2.0, yaw_mode="fixed",
                 centre_bearing=None):
        if radius <= 0 or speed <= 0 or laps <= 0:
            raise ValueError("radius, speed and laps must be positive")
        if yaw_mode not in ("fixed", "tangent", "centre"):
            raise ValueError(f"yaw_mode {yaw_mode!r}")
        self.p0 = np.asarray(p0, float)[:2]
        self.yaw0 = float(yaw0)
        self.R = float(radius)
        self.dir = 1.0 if direction >= 0 else -1.0
        self.yaw_mode = yaw_mode
        self.centre_bearing = centre_bearing
        self.centre = circle_centre(self.p0, self.yaw0, self.R, self.dir, centre_bearing)
        rel = self.p0 - self.centre
        self.theta0 = math.atan2(rel[1], rel[0])
        # trapezoidal profile on the angle flown: alpha = angular acceleration
        w_max = float(speed) / self.R
        total = 2.0 * math.pi * float(laps)
        alpha = w_max / max(float(ramp_s), 1e-3)
        if total < w_max * w_max / alpha:            # too short for a cruise: triangular
            w_max = math.sqrt(total * alpha)
        self.w_max, self.alpha = w_max, alpha
        self.t_ramp = w_max / alpha
        self.phi_ramp = 0.5 * alpha * self.t_ramp ** 2
        self.phi_cruise = total - 2.0 * self.phi_ramp
        self.t_cruise = self.phi_cruise / w_max
        self.duration = 2.0 * self.t_ramp + self.t_cruise
        self.total = total

    def profile(self, t):
        """(angle flown, angular rate, angular acceleration) at t s into the circle."""
        a, wm, tr, tc = self.alpha, self.w_max, self.t_ramp, self.t_cruise
        if t <= 0.0:
            return 0.0, 0.0, 0.0
        if t < tr:
            return 0.5 * a * t * t, a * t, a
        if t < tr + tc:
            return self.phi_ramp + wm * (t - tr), wm, 0.0
        if t < self.duration:
            tau = t - tr - tc
            return self.phi_ramp + self.phi_cruise + wm * tau - 0.5 * a * tau * tau, wm - a * tau, -a
        return self.total, 0.0, 0.0

    def at(self, t):
        phi, w, wdot = self.profile(t)
        th = self.theta0 + self.dir * phi
        c, s_ = math.cos(th), math.sin(th)
        R = self.R
        p_ref = self.centre + R * np.array([c, s_])
        thd = self.dir * w                                     # d(theta)/dt
        v_ref = R * thd * np.array([-s_, c])
        a_ff = R * self.dir * wdot * np.array([-s_, c]) - R * thd * thd * np.array([c, s_])
        if self.yaw_mode == "tangent":
            yaw_ref = math.atan2(v_ref[1], v_ref[0]) if abs(thd) > 1e-6 else self.yaw0
        elif self.yaw_mode == "centre":
            yaw_ref = math.atan2(-s_, -c)
        else:
            yaw_ref = self.yaw0
        return {"p_ref": p_ref, "v_ref": v_ref, "a_ff": a_ff, "yaw_ref": yaw_ref, "theta": th,
                "speed": abs(R * thd), "progress": phi, "done": t >= self.duration}


SYSID_BEARINGS = {"fwd": 0.0, "back": math.pi, "left": -math.pi / 2.0, "right": math.pi / 2.0}


class StepReference:
    """The sysid box test's reference: position STEPS along one arm off the nose, from a
    hover point. Out `step_m` along `arm` (SYSID_BEARINGS) and held `hold_s`, back to the
    hover point and held `hold_s`, `reps` times. The reference jumps -- no ramp, no
    feed-forward -- because the step response is what the run is for. Yaw holds `yaw0`.

    `at(t)` -> dict(p_ref, v_ref, a_ff, yaw_ref, segment, out, done); `duration` s."""

    def __init__(self, p0, yaw0, step_m, arm, hold_s, reps=1):
        if arm not in SYSID_BEARINGS:
            raise ValueError(f"arm {arm!r}: one of {sorted(SYSID_BEARINGS)}")
        if step_m <= 0 or hold_s <= 0 or int(reps) < 1:
            raise ValueError("step_m and hold_s must be positive, reps at least 1")
        self.p0 = np.asarray(p0, float)[:2].copy()
        self.yaw0 = float(yaw0)
        self.arm = arm
        self.step_m = float(step_m)
        self.hold_s = float(hold_s)
        self.reps = int(reps)
        b = self.yaw0 + SYSID_BEARINGS[arm]
        self.p_out = self.p0 + self.step_m * np.array([math.cos(b), math.sin(b)])
        self.n_segments = 2 * self.reps
        self.duration = self.n_segments * self.hold_s

    def at(self, t):
        seg = min(max(int(t // self.hold_s), 0), self.n_segments - 1)
        out = seg % 2 == 0 and t < self.duration
        return {"p_ref": (self.p_out if out else self.p0).copy(), "v_ref": np.zeros(2), "a_ff": np.zeros(2),
                "yaw_ref": self.yaw0, "segment": seg, "out": out, "done": t >= self.duration}


class CircleFollower:
    """Path following on a circle: the reference is where the drone IS on the
    circle, not where a clock says it should be.

    Geometry as CircleReference: the drone starts on the circle with the centre
    `radius` away along `centre_bearing` (by default to its right for direction=+1,
    left for -1). Each `update(dt, p, v)`:

      1. projects p onto the circle -> the reference point; the position error
         the hover law sees is the cross-track distance alone;
      2. accumulates progress (the angle flown, unwrapped, with a monotone floor
         so being pushed back never counts as backwards) and sets the speed
         from it: accelerate at `speed`/`ramp_s` from rest, cruise, and
         decelerate by the along-track distance left, sqrt(2 a d), so the lap
         ends at rest at the start whatever the timing;
      3. the velocity reference is the tangent times that speed, plus an
         along-track speed integral (`speed_ki`, clamped, and frozen while the
         speed error exceeds `speed_int_band` so a hold cannot wind it up)
         that removes drag;
      4. the feed-forward is the tangential acceleration of the profile and
         the centripetal acceleration v^2/R at the drone's MEASURED along-track
         speed -- the bank the circle needs at the speed actually flown, not at
         the speed asked for.

    Once `laps` are flown and the speed has ramped out, `done` is set and the
    reference is pinned to the start point. `duration` is the nominal lap time
    (the sequence uses a multiple of it as a timeout). Yaw modes as
    CircleReference.

    `update(dt, p_ne, v_ne)` -> dict(p_ref, v_ref, a_ff, yaw_ref, theta,
    cross_track, progress, speed, done).
    """

    def __init__(self, p0, yaw0, radius, speed, laps=1.0, direction=+1, ramp_s=2.0, yaw_mode="fixed",
                 centre_bearing=None, speed_ki=2.0, speed_int_max=0.3, speed_int_band=0.25):
        if radius <= 0 or speed <= 0 or laps <= 0:
            raise ValueError("radius, speed and laps must be positive")
        if yaw_mode not in ("fixed", "tangent", "centre"):
            raise ValueError(f"yaw_mode {yaw_mode!r}")
        self.p0 = np.asarray(p0, float)[:2]
        self.yaw0 = float(yaw0)
        self.R = float(radius)
        self.speed = float(speed)
        self.dir = 1.0 if direction >= 0 else -1.0
        self.yaw_mode = yaw_mode
        self.accel = self.speed / max(float(ramp_s), 1e-3)
        self.total = 2.0 * math.pi * float(laps)
        self.speed_ki, self.speed_int_max = float(speed_ki), float(speed_int_max)
        self.speed_int_band = float(speed_int_band)
        self.centre_bearing = centre_bearing
        self.centre = circle_centre(self.p0, self.yaw0, self.R, self.dir, centre_bearing)
        rel = self.p0 - self.centre
        self.theta0 = math.atan2(rel[1], rel[0])
        # nominal timing, as CircleReference's trapezoid
        d_total = self.total * self.R
        d_ramp = 0.5 * self.speed ** 2 / self.accel
        if d_total < 2.0 * d_ramp:
            v_pk = math.sqrt(d_total * self.accel)
            self.duration = 2.0 * v_pk / self.accel
        else:
            self.duration = 2.0 * self.speed / self.accel + (d_total - 2.0 * d_ramp) / self.speed
        self.reset()

    def reset(self):
        self.theta_prev = self.theta0
        self.phi_raw = 0.0              # unwrapped angle flown, signed in the travel direction
        self.progress = 0.0             # the monotone floor of phi_raw
        self.v_cmd = 0.0
        self.i_speed = 0.0
        self.done = False

    def update(self, dt, p_ne, v_ne):
        dt = max(1e-3, float(dt))
        p = np.asarray(p_ne, float)[:2]
        v = np.asarray(v_ne, float)[:2]
        R = self.R
        rel = p - self.centre
        r = float(np.linalg.norm(rel))
        theta = math.atan2(rel[1], rel[0]) if r > 0.1 * R else self.theta_prev   # near the centre: keep the last
        self.phi_raw += self.dir * wrap_pi(theta - self.theta_prev)
        self.theta_prev = theta
        self.progress = max(self.progress, self.phi_raw)
        c, s_ = math.cos(theta), math.sin(theta)
        t_hat = self.dir * np.array([-s_, c])          # along the travel direction
        n_hat = -np.array([c, s_])                     # toward the centre

        # speed from progress: ramp up from rest, cruise, ramp down by the distance left
        remaining = max(0.0, self.total - self.progress) * R
        v_new = min(self.v_cmd + self.accel * dt, self.speed, math.sqrt(2.0 * self.accel * remaining))
        a_along = (v_new - self.v_cmd) / dt
        self.v_cmd = v_new
        if remaining <= 1e-6 and self.v_cmd < 0.02:
            self.done = True
        if self.done:
            self.v_cmd, self.i_speed, a_along = 0.0, 0.0, 0.0
            p_ref, v_ref, a_ff = self.p0.copy(), np.zeros(2), np.zeros(2)
        else:
            v_along = float(v @ t_hat)
            dv = self.v_cmd - v_along
            if abs(dv) < self.speed_int_band:
                self.i_speed = clamp(self.i_speed + self.speed_ki * dv * dt,
                                     -self.speed_int_max, self.speed_int_max)
            p_ref = self.centre + R * np.array([c, s_])
            v_ref = (self.v_cmd + self.i_speed) * t_hat
            a_ff = a_along * t_hat + (max(v_along, 0.0) ** 2 / R) * n_hat
        if self.yaw_mode == "tangent":
            yaw_ref = math.atan2(t_hat[1], t_hat[0])
        elif self.yaw_mode == "centre":
            yaw_ref = math.atan2(n_hat[1], n_hat[0])
        else:
            yaw_ref = self.yaw0
        return {"p_ref": p_ref, "v_ref": v_ref, "a_ff": a_ff, "yaw_ref": yaw_ref, "theta": theta,
                "cross_track": r - R, "progress": self.progress, "speed": self.v_cmd, "done": self.done}


# ============================================================ the law =====
class HoverGains:
    """Every number the cascade uses, in SI (rad, m, s). Built from the CLI in
    `from_args`; conservative on purpose -- the first flights are slow."""

    def __init__(self, **kw):
        # position -> acceleration (NED, horizontal)
        self.pos_kp = 0.6          # m/s^2 per m
        self.pos_kd = 0.9          # m/s^2 per m/s
        self.pos_ki = 0.05         # m/s^2 per m*s
        self.pos_err_max = 1.0     # m, error clamp (IMU-only position drifts)
        self.pos_int_max = 0.5     # m/s^2, integrator clamp
        self.tilt_max = math.radians(8.0)
        self.tilt_slew = math.radians(30.0)    # rad/s, attitude-reference slew
        # attitude -> body rate
        self.att_kp = 4.0          # 1/s   (deg/s per deg)
        self.att_kd = 0.15         # -     rate damping on the measured body rate
        self.yaw_kp = 1.5          # 1/s
        self.rate_max = math.radians(90.0)
        self.yaw_rate_max = math.radians(45.0)
        self.ang_accel_max = math.radians(300.0)   # rad/s^2, slew on the rate demand
        self.rate_tau = 0.04       # s, low-pass on the rate demand
        # altitude -> throttle
        self.hover_throttle = 0.38
        self.idle_throttle = 0.06
        self.max_throttle = 0.60
        self.alt_kp = 0.10         # throttle per m
        self.alt_kd = 0.08         # throttle per m/s
        self.alt_ki = 0.02         # throttle per m*s
        self.alt_int_max = 0.05    # throttle
        self.thr_slew = 0.5        # throttle per s
        self.thr_floor_frac = 0.0  # floor at this x hover_throttle (0: idle_throttle only). The
                                   # level law has thr_band; this loop had nothing, and a P term
                                   # on a wrong estimate cut run 0023 to 47 % of hover thrust
        self.tilt_comp_max = math.radians(20.0)   # cap on the 1/cos(tilt) thrust boost
        for k, v in kw.items():
            if not hasattr(self, k):
                raise TypeError(f"HoverGains has no field {k!r}")
            setattr(self, k, v)

    @classmethod
    def from_args(cls, a):
        """From an argparse namespace with start_sequence.py's flag names (degrees on the CLI)."""
        return cls(pos_kp=a.pos_kp, pos_kd=a.pos_kd, pos_ki=a.pos_ki, pos_err_max=a.pos_err_max,
                   pos_int_max=a.pos_int_max,
                   tilt_max=math.radians(a.tilt_max_deg), tilt_slew=math.radians(a.tilt_slew_dps),
                   att_kp=a.att_kp, att_kd=a.att_kd, yaw_kp=a.yaw_kp,
                   rate_max=math.radians(a.max_rate_dps), yaw_rate_max=math.radians(a.max_yaw_rate_dps),
                   ang_accel_max=math.radians(a.max_ang_accel_dps2), rate_tau=a.rate_tau_s,
                   hover_throttle=a.hover_throttle, idle_throttle=a.idle_throttle,
                   max_throttle=a.max_throttle, alt_kp=a.alt_kp, alt_kd=a.alt_kd, alt_ki=a.alt_ki,
                   thr_slew=a.thr_slew, thr_floor_frac=getattr(a, "thr_floor_frac", 0.0))


class HoverController(Controller):
    """The cascade. Pure arithmetic, no I/O: `step()` takes the state and the
    reference and returns sticks, throttle and everything worth logging.

    State: p, v in NED (m, m/s); roll, pitch, yaw (rad, aerospace ZYX, FRD body);
    w_body (rad/s, bias-corrected); z_up, vz_up (m, m/s above the pad; the
    altitude source may differ from p, v -- the FC baro by default).
    Reference: p_ref (north, east), yaw_ref, z_ref_up, vz_ref_up.
    """

    def __init__(self, gains, curves, stick_signs=(1.0, 1.0, 1.0), hold="position"):
        self.g = gains
        self.plant = RateSticks(curves, stick_signs)
        self.curves = self.plant.curves        # (roll, pitch, yaw) RateCurve
        self.stick_signs = self.plant.stick_signs
        self.hold = hold                       # position | velocity | level
        self.reset(gains.hover_throttle)

    def reset(self, throttle_now):
        """Bumpless engage: integrators zero, rate demand zero, attitude reference level."""
        self.p_ref = np.zeros(2)
        self.yaw_ref = 0.0
        self.pos_int = np.zeros(2)
        self.alt_int = 0.0
        self.att_ref = np.zeros(2)             # roll, pitch reference after the slew
        self.w_cmd = np.zeros(3)               # the filtered rate demand actually sent
        self.thr_prev = float(throttle_now)

    def set_reference(self, p_ne, yaw):
        self.p_ref = np.array(p_ne[:2], float)
        self.yaw_ref = float(yaw)

    # ------------------------------------------------------------- step ---
    def step(self, dt, p, v, roll, pitch, yaw, w_body, z_up, vz_up, z_ref_up, vz_ref_up=0.0,
             v_ref_ne=(0.0, 0.0), a_ff_ne=(0.0, 0.0), hold=None, hover_throttle=None):
        """v_ref_ne, a_ff_ne: the reference's own velocity and acceleration (NED, horizontal),
        zero for a hover; a moving reference (CircleReference) supplies them so the loop
        only corrects error rather than driving the motion."""
        g = self.g
        dt = max(1e-3, min(float(dt), 0.1))
        p = np.asarray(p, float)
        v = np.asarray(v, float)
        w = np.asarray(w_body, float)

        # 1. position -> horizontal acceleration demand (NED) --------------
        e = self.p_ref - p[:2]
        en = float(np.linalg.norm(e))
        if en > g.pos_err_max:
            e = e * (g.pos_err_max / en)
        ev = np.asarray(v_ref_ne, float) - v[:2]
        a_ne = np.asarray(a_ff_ne, float).copy()
        # `hold` and `hover_throttle` come in PER TICK when the caller has something
        # this object cannot know: the gate anchor knows its landmark has gone stale,
        # and the sequence knows the pack has sagged. Both used to be written onto
        # this object from outside every tick -- self.hover.hold = ... in gate_hold,
        # self.hover.g.hover_throttle = ... in start_sequence. Same values, same
        # ticks, no reach-in. None keeps whatever the object was built with.
        hold = self.hold if hold is None else hold
        if hold == "position":
            self.pos_int = np.clip(self.pos_int + e * dt * g.pos_ki, -g.pos_int_max, g.pos_int_max)
            a_ne += g.pos_kp * e + g.pos_kd * ev + self.pos_int
        elif hold == "velocity":
            a_ne += g.pos_kd * ev
        a_max = G * math.tan(g.tilt_max)
        an = float(np.linalg.norm(a_ne))
        if an > a_max:
            a_ne = a_ne * (a_max / an)

        # 2. acceleration -> attitude reference in the heading frame ------
        # +roll: right wing down -> right; +pitch: nose up -> backward
        roll_des, pitch_des = tilt_from_accel(a_ne, yaw, g.tilt_max)
        want = np.array([roll_des, pitch_des])
        step = g.tilt_slew * dt
        d = np.clip(want - self.att_ref, -step, step)
        w_ff = np.array([d[0] / dt, d[1] / dt, 0.0])
        self.att_ref = self.att_ref + d

        # 3. attitude -> body-rate demand, damped, bounded, smoothed -------
        e_att = np.array([self.att_ref[0] - roll, self.att_ref[1] - pitch, wrap_pi(self.yaw_ref - yaw)])
        kp = np.array([g.att_kp, g.att_kp, g.yaw_kp])
        w_raw = w_ff + kp * e_att - g.att_kd * w
        lim = np.array([g.rate_max, g.rate_max, g.yaw_rate_max])
        self.w_cmd, w_raw = rate_shape(self.w_cmd, w_raw, dt, lim,
                                       g.ang_accel_max, g.rate_tau)

        # 4. altitude -> throttle, tilt-compensated -----------------------
        ez = z_ref_up - z_up
        self.alt_int = clamp(self.alt_int + g.alt_ki * ez * dt, -g.alt_int_max, g.alt_int_max)
        u_hover = g.hover_throttle if hover_throttle is None else float(hover_throttle)
        thr_v = u_hover + g.alt_kp * ez + g.alt_kd * (vz_ref_up - vz_up) + self.alt_int
        tilt = math.acos(clamp(math.cos(roll) * math.cos(pitch), -1.0, 1.0))
        thr = thr_v / math.cos(min(tilt, g.tilt_comp_max))
        # the floor: a fraction of hover the loop may not cut below however wrong the estimate
        # (0.7 x hover = 49 % of hover thrust on a quadratic map, -5 m/s^2: a descent, never
        # a drop); SETTLE takes the throttle to idle outside this loop
        thr = clamp(thr, max(g.idle_throttle, g.thr_floor_frac * u_hover), g.max_throttle)
        thr = clamp(thr, self.thr_prev - g.thr_slew * dt, self.thr_prev + g.thr_slew * dt)
        self.thr_prev = thr

        # 5. rates -> sticks through the FC's rate curves ------------------
        sr, sp, sy_ = self.plant.sticks(self.w_cmd)
        return {
            "sticks": (sr, sp, sy_), "throttle": thr, "w_cmd": self.w_cmd.copy(),
            "w_raw": w_raw, "att_ref": self.att_ref.copy(), "e_att": e_att, "a_ne": a_ne,
            "pos_err": e, "pos_int": self.pos_int.copy(), "alt_int": self.alt_int, "tilt": tilt,
        }
