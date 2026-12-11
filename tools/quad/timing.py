"""The course spline, timed for a quadrotor model: how fast the model can fly the path, and every
state and rotor speed it needs on the way.

    path = course_path.CoursePath([0, 0, -1.35], course_path.race_path())
    fit = timing.fit(path, model.load(), timing.Limits())
    tr = fit.sample(1000.0)            # t, p, v, a, j, yaw, R, w, w_dot, thrust, omega (the rotors), ...

The path stays the path: only its timing is chosen. It is a path-constrained time
parametrisation: the phase-plane method of Bobrow, Dubowsky and Gibson 1985 and Shin and McKay
1985, as TOPP-RA (Pham and Pham 2018) does it for robot arms. The quadrotor's limits reach the
path through Mellinger and Kumar 2011's differential flatness:

  1. flatness   at station s, with speed^2 x = s'^2 and s'' = u, the thrust the body must make,
                per unit mass, is
                    f = u p'(s) + x p''(s) - g + (d |v| + c_q |v|^2) T        (NED)
                with the drag isotropic (d the body's horizontal coefficient). It is linear in u.
  2. limits     |f| <= thrust_frac x the four rotors' ceiling / m (the rest is left to the attitude
                loop); f within tilt_max of vertical; f's upward part >= thrust_min x g. At each
                (s, x) these leave an interval of u, in closed form (u_interval). And caps on the
                speed alone: v_max; the body rate the path's own curvature rate asks for
                (v^3 |p'''| <= rate_max x g); a jerk-limited start from rest and stop.
  3. profile    the maximum-velocity curve (the largest x with any u at all, under the caps), then
                a forward pass (accelerate as hard as allowed) and a backward pass (brake as hard
                as allowed), from rest at the start to rest at the end: the bang-bang profile, the
                fastest the limits allow.
  4. smoothing  a bang-bang profile steps the acceleration, which asks the attitude to jump. The
                speed is eroded (a sliding minimum) and then averaged twice, over a window of
                smooth_s at the local speed (at least smooth_m), and finally held under the
                bang-bang profile: never faster than it anywhere. Then (repass) the two passes
                again under the smoothed speed: the smoothing does not keep the speed's rate of
                change within the limits, and the passes do, only ever slowing it.
  5. sample     t(s) by integration; p(t) on a uniform clock, padded with pad_s of hover at both
                ends and low-passed both ways (lowpass_hz). The low-pass is what makes the path
                flyable: the spline is only C2, so its curvature rate steps at every knot, which
                at speed asks the body rate to step (an infinite torque); the filter turns each
                step into a smooth transition, and `report` gives how far that moves the
                trajectory off the spline (about a centimetre). The filter is a Gaussian, a
                kernel nowhere negative: each low-passed thrust is then a weighted mean of the
                profile's (the drag's square term aside), and the limits are convex sets (the
                ball, the floor's half-space, the tilt's cone), so it keeps them. A Butterworth's
                overshoot did not: 3-4 deg over the tilt limit where the profile turns sharply
                (lowpass="butter" keeps it, for the results before 2026-10-13). Then v, a, j by differencing; the
                attitude: body z along -f (Mellinger and Kumar), turned by the shortest rotation,
                the heading pulled toward the path's (held where the path is near vertical,
                low-passed), or toward a heading law's (handoff.py: the stack's handoff), at a
                bounded rate (_attitude says why not their yaw construction); the
                body rates and their rates by differencing the attitude; the torques
                J w' + w x J w; and the four rotor speeds through the mixer. Those are the fit's
                verdict: inside [omega_min, omega_max] the model can fly it.

The geometry is a C2 cubic spline through the course path's arc-length table (pts over s), so p',
p'' and p''' exist everywhere. p' is the unit tangent to within the table's resolution.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

G = 9.80665
GV = np.array([0.0, 0.0, G])                  # gravity, NED


@dataclass
class Limits:
    """What the timing may ask of the model. SI, angles in degrees."""
    thrust_frac: float = 0.75     # of the four rotors' ceiling, for the path: the rest is the attitude loop's
    thrust_min: float = 0.25      # x g: the upward specific thrust never drops under this (a dive's floor)
    tilt_max_deg: float = 50.0    # the target (owner, 2026-10-13); the ANGLE mode level_limit our FCs fly with is 55
    v_max: float = 20.0           # m/s
    rate_max_dps: float = 800.0   # the body rate the path's curvature rate may ask for: v^3 |p'''| <= rate x g
    jerk_ends: float = 30.0       # m/s^3: the start from rest and the stop are jerk-limited at this
    smooth_s: float = 0.2         # s, the speed profile's smoothing window at speed (step 4) ...
    smooth_m: float = 1.0         # m, ... and at least this long; then, with repass, the two passes again
    repass: bool = True           # under the smoothed speed, so its acceleration keeps the limits too (2026-10-13)
    lowpass_hz: float = 3.0       # the timed position's zero-phase low-pass (step 5); 0: none ...
    lowpass: str = "gauss"        # ... a Gaussian at half its gain there ("butter": the 4th-order Butterworth
                                  # run both ways, the low-pass until 2026-10-13, whose overshoot breaks the limits)
    pad_s: float = 1.0            # s of hover before and after, so the low-pass starts and ends at rest
    ds: float = 0.05              # m, the profile's grid
    yaw_lowpass_hz: float = 0.5   # the heading target's zero-phase low-pass
    yaw_hold_xy: float = 0.3      # hold the heading where the tangent's horizontal part is under this
    yaw_gain: float = 2.0         # 1/s: the heading's correction toward the target (step 5) ...
    yaw_rate_max_dps: float = 120.0   # ... and its rate's limit


def _attitude(zb, yaw_target, dt, gain, rate_max, ff=0.0):
    """The reference attitude, (N, 3, 3), its third column zb (the thrust's direction, body z).

    Not Mellinger and Kumar's construction (body x as close to a world heading as z allows): at a
    large tilt that one turns the body about its own z whenever z moves, and a quadrotor's yaw
    torque is its weakest (k_m / k_f ~ 0.013 m), so at the top of the climb to gate 9t it asked
    the rotors for 0.10 N m of yaw at 7.6 m/s2 of thrust, which two of them cannot give. Here z
    is turned by the shortest rotation from one sample to the next (no turn about z at all), and
    the heading (body x's, on the horizontal) is pulled toward the target by a turn about z of
    gain x the error, plus ff x the target's own rate, at most rate_max: the only yaw the body is
    asked for. ff 0 for the path's heading (a low-passed target, followed); 1 for a law that turns
    the nose on purpose (handoff.py), so the nose does not trail it."""
    def frame(z, yaw):
        xc = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        y = np.cross(z, xc)
        y /= np.linalg.norm(y)
        return np.column_stack([np.cross(y, z), y, z])

    def turn(axis, angle):
        """Rodrigues: the rotation of `angle` about the unit `axis`."""
        K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)

    n = len(zb)
    rate_t = ff * np.gradient(yaw_target, dt) if ff else np.zeros(n)
    R = np.empty((n, 3, 3))
    R[0] = frame(zb[0], yaw_target[0])
    for k in range(1, n):
        z0, z1 = R[k - 1][:, 2], zb[k]
        ax = np.cross(z0, z1)
        sn = np.linalg.norm(ax)
        Rk = turn(ax / sn, math.atan2(sn, float(z0 @ z1))) @ R[k - 1] if sn > 1e-12 else R[k - 1].copy()
        err = (yaw_target[k] - math.atan2(Rk[1, 0], Rk[0, 0]) + math.pi) % (2.0 * math.pi) - math.pi
        R[k] = turn(z1, max(-rate_max, min(rate_max, rate_t[k] + gain * err)) * dt) @ Rk
    return R


def u_interval(e, c, A, fmin, cos_t):
    """The interval [lo, hi] of u that keeps f = u e + c within the limits, for arrays of e and c (N, 3):

        |f| <= A,     f . up >= fmin,     f . up >= cos_t |f|      (up = -z, NED)

    The three sets are convex, so on the line u -> u e + c each is an interval, and so is their
    intersection. Returns (lo, hi, ok); ok is False where the interval is empty. fmin > 0 picks the
    cone's upper nappe, so the cone's quadratic needs no nappe test of its own."""
    e, c = np.atleast_2d(e), np.atleast_2d(c)
    ee, ec, cc = (e * e).sum(1), (e * c).sum(1), (c * c).sum(1)
    al, be = -e[:, 2], -c[:, 2]                     # e . up, c . up
    lo, hi = np.full(ee.shape, -np.inf), np.full(ee.shape, np.inf)
    # the ball |u e + c| <= A
    disc = ec * ec - ee * (cc - A * A)
    ok = disc >= 0.0
    sq = np.sqrt(np.maximum(disc, 0.0))
    lo, hi = np.maximum(lo, (-ec - sq) / ee), np.minimum(hi, (-ec + sq) / ee)
    # the floor al u + be >= fmin
    eps = 1e-12
    pos, neg = al > eps, al < -eps
    lo = np.where(pos, np.maximum(lo, (fmin - be) / np.where(pos, al, 1.0)), lo)
    hi = np.where(neg, np.minimum(hi, (fmin - be) / np.where(neg, al, 1.0)), hi)
    ok &= ~(~pos & ~neg & (be < fmin))
    # the tilt cone, squared: q2 u^2 + q1 u + q0 >= 0
    k2 = cos_t * cos_t
    q2, q1, q0 = al * al - k2 * ee, 2.0 * (al * be - k2 * ec), be * be - k2 * cc
    dq = q1 * q1 - 4.0 * q2 * q0
    sqq = np.sqrt(np.maximum(dq, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ra, rb = (-q1 - sqq) / (2.0 * q2), (-q1 + sqq) / (2.0 * q2)
    r_lo, r_hi = np.minimum(ra, rb), np.maximum(ra, rb)
    concave, convex = q2 < -eps, q2 > eps
    # concave: inside the double cone between the roots (the floor has already ruled out the lower nappe)
    ok &= ~(concave & (dq < 0.0))
    lo = np.where(concave, np.maximum(lo, r_lo), lo)
    hi = np.where(concave, np.minimum(hi, r_hi), hi)
    # convex: a line steeper than the cone; the upper nappe is the half-line on the side al points to
    lo = np.where(convex & (al > 0.0), np.maximum(lo, r_hi), lo)
    hi = np.where(convex & (al <= 0.0), np.minimum(hi, r_lo), hi)
    # degenerate (q2 = 0): linear
    flat = ~concave & ~convex
    with np.errstate(divide="ignore", invalid="ignore"):
        root = -q0 / q1
    lo = np.where(flat & (q1 > eps), np.maximum(lo, root), lo)
    hi = np.where(flat & (q1 < -eps), np.minimum(hi, root), hi)
    ok &= ~(flat & (np.abs(q1) <= eps) & (q0 < 0.0))
    ok &= lo <= hi
    return lo, hi, ok


def _windowed(v, radius, op):
    """op over [k - r_k, k + r_k] at every k (radius: an int array)."""
    n = len(v)
    return np.array([op(v[max(k - radius[k], 0):k + radius[k] + 1]) for k in range(n)])


class Fit:
    """The timed path: the profile on the s grid (s, v_cap, v_mvc, v_bb, v), its clock t, and sample()."""

    def __init__(self, path, P, lim, s0, s1):
        self.path, self.P, self.lim = path, P, lim
        s_tab, keep = np.unique(np.asarray(path.s, float), return_index=True)
        self.geo = CubicSpline(s_tab, np.asarray(path.pts, float)[keep], axis=0)
        n = max(int(math.ceil((s1 - s0) / lim.ds)), 2)
        self.s = np.linspace(s0, s1, n + 1)
        self.e, self.d2 = self.geo(self.s, 1), self.geo(self.s, 2)
        self.en2 = (self.e * self.e).sum(1)
        self.A = lim.thrust_frac * 4.0 * P.f_max / P.mass
        self.fmin = lim.thrust_min * G
        self.cos_t = math.cos(math.radians(lim.tilt_max_deg))
        self.d_h = float(P.drag_lin[0])
        self.v_cap = self._caps()
        self.v_mvc = self._mvc()
        self.v_bb = self._passes(self.v_mvc)
        # the smoothing keeps the speed under the bang-bang profile, not its rate of change within the
        # limits: passed again under the smoothed speed, it is (0 to 12 % of the stations broke them)
        self.v = self._passes(self._smooth()) if lim.repass else self._smooth()
        # the clock: the trapezoid of ds / v (v is 0 only at the two ends)
        dv = self.v[1:] + self.v[:-1]
        self.t = np.concatenate([[0.0], np.cumsum(2.0 * np.diff(self.s) / np.maximum(dv, 1e-9))])
        self.duration = float(self.t[-1])

    # the constant part of f at speed^2 x (the drag included), for stations idx
    def _c(self, idx, x):
        e, d2 = self.e[idx], self.d2[idx]
        en = np.sqrt(self.en2[idx])
        sx = np.sqrt(np.maximum(x, 0.0))
        drag = (self.d_h * sx + self.P.drag_quad * x * en)[..., None] * e
        return x[..., None] * d2 - GV + drag

    def _specific_thrust(self, a, v):
        """The specific thrust (NED, per unit mass) for the trajectory's acceleration and velocity,
        (N, 3): a - g plus the planning drag (isotropic). A model with another drag overrides it
        (tools/quad/gollum_timing.py)."""
        speed = np.linalg.norm(v, axis=1)
        return a - GV + (self.d_h + self.P.drag_quad * speed)[:, None] * v

    def _bounds(self, idx, x):
        return u_interval(self.e[idx], self._c(idx, x), self.A, self.fmin, self.cos_t)

    def _caps(self):
        """The speed caps that are not a thrust limit: v_max; the body rate the path's curvature
        rate asks for, v^3 |p'''| <= rate_max g (|p'''| an envelope: its largest within 1 m,
        averaged over 1 m, so the table's cell-to-cell steps do not set it); the jerk-limited
        start and stop (from rest under a constant jerk j, v = (j / 2) (6 s / j)^(2/3))."""
        lim = self.lim
        d3 = np.linalg.norm(self.geo(self.s, 3), axis=1)
        r = np.full(len(self.s), max(int(round(1.0 / lim.ds)), 1))
        d3 = _windowed(_windowed(d3, r, np.max), r // 2, np.mean)
        j_rate = math.radians(lim.rate_max_dps) * G
        v_rate = np.cbrt(j_rate / np.maximum(d3, 1e-9))
        j = lim.jerk_ends                              # s = j t^3 / 6, v = j t^2 / 2
        d0, d1 = self.s - self.s[0], self.s[-1] - self.s
        v_ends = 0.5 * j * np.cbrt(6.0 * np.minimum(d0, d1) / j) ** 2
        return np.minimum.reduce([np.full(len(self.s), lim.v_max), v_rate, v_ends])

    def _mvc(self):
        """The largest speed with any feasible u, at every station, under the caps: bisection on x."""
        idx = np.arange(len(self.s))
        x_cap = self.v_cap ** 2 / self.en2
        lo, hi = np.zeros(len(idx)), x_cap.copy()
        ok_hi = self._bounds(idx, hi)[2]
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            ok = self._bounds(idx, mid)[2]
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
        x = np.where(ok_hi, x_cap, lo)
        return np.sqrt(x * self.en2)

    def _passes(self, v_cap):
        """Forward from rest at the start, backward from rest at the end, under the speed v_cap; speed
        on the grid."""
        n = len(self.s)
        x = v_cap ** 2 / self.en2
        x[0] = x[-1] = 0.0
        ds = np.diff(self.s)
        for i in range(n - 1):                        # accelerate as hard as allowed
            lo, hi, ok = self._bounds([i], np.array([x[i]]))
            u = hi[0] if ok[0] else 0.0
            x[i + 1] = min(x[i + 1], max(x[i] + 2.0 * ds[i] * u, 0.0))
        for i in range(n - 1, 0, -1):                 # brake as hard as allowed
            lo, hi, ok = self._bounds([i], np.array([x[i]]))
            u = lo[0] if ok[0] else 0.0
            x[i - 1] = min(x[i - 1], max(x[i] - 2.0 * ds[i - 1] * u, 0.0))
        return np.sqrt(x * self.en2)

    def _smooth(self):
        """Erode over twice the window, average twice over it, hold under the bang-bang profile. The
        window is smooth_s at the bang-bang speed, at least smooth_m, and shrinks toward the two
        ends (at most half the distance to the end), so the speed is 0 only at the ends."""
        lim, n = self.lim, len(self.s)
        i = np.arange(n)
        length = np.maximum(lim.smooth_m, lim.smooth_s * self.v_bb)
        r = np.maximum(np.round(length / 2.0 / lim.ds).astype(int), 1)
        r = np.minimum(r, np.minimum(i, n - 1 - i) // 2)
        v = _windowed(self.v_bb, np.minimum(2 * r, np.minimum(i, n - 1 - i) // 2), np.min)
        v = _windowed(v, r, np.mean)
        v = _windowed(v, r, np.mean)
        return np.minimum(v, self.v_bb)

    # ---- the trajectory on a uniform clock ---------------------------------------------------------

    def sample(self, rate_hz=1000.0, heading=None):
        """Every reference the model needs, at `rate_hz`: a dict of arrays (N rows), t from 0 at the
        start of the hover pad. The heading is the path's own unless `heading` gives one:
        heading(t, p, s, zb, dt) -> (target, dict of what it logged), as handoff.Heading."""
        P, lim = self.P, self.lim
        dt = 1.0 / rate_hz
        n_pad = int(round(lim.pad_s * rate_hz))
        tc = np.arange(0.0, self.duration + 0.5 * dt, dt)
        s = np.interp(tc, self.t, self.s)
        s = np.concatenate([np.full(n_pad, s[0]), s, np.full(n_pad, s[-1])])
        p_spline = self.geo(s)
        t = np.arange(len(s)) * dt
        # the low-pass, zero-phase: the hover pads make it start and end at rest
        p = p_spline
        if lim.lowpass_hz > 0.0 and lim.lowpass == "gauss":
            from scipy.ndimage import gaussian_filter1d
            sigma = math.sqrt(2.0 * math.log(2.0)) / (2.0 * math.pi * lim.lowpass_hz) * rate_hz
            p = gaussian_filter1d(p_spline, sigma, axis=0, mode="nearest")
        elif lim.lowpass_hz > 0.0:
            from scipy.signal import butter, filtfilt
            b, a_ = butter(4, lim.lowpass_hz, fs=rate_hz)
            p = filtfilt(b, a_, p_spline, axis=0, padtype="constant")
        v = np.gradient(p, dt, axis=0)
        a = np.gradient(v, dt, axis=0)
        j = np.gradient(a, dt, axis=0)
        # the specific thrust (planning drag: isotropic), its direction body -z
        speed = np.linalg.norm(v, axis=1)
        f = self._specific_thrust(a, v)
        fn = np.linalg.norm(f, axis=1)
        zb = -f / fn[:, None]
        extra = {}
        if heading is not None:                         # a heading law's, its rate fed forward
            yaw_target, extra = heading(t, p, s, zb, dt)
            ff = 1.0
        else:                                           # the path's heading, held where the path is
            e = self.geo(s, 1)                          # near vertical, low-passed both ways
            exy = np.hypot(e[:, 0], e[:, 1])
            heading_ = np.arctan2(e[:, 1], e[:, 0])
            held = exy < lim.yaw_hold_xy * np.linalg.norm(e, axis=1)
            if held.all():
                heading_[:] = 0.0
            else:
                first = int(np.argmax(~held))
                heading_[:first] = heading_[first]
                for k in np.flatnonzero(held[first:]) + first:
                    heading_[k] = heading_[k - 1]
            yaw_target = np.unwrap(heading_)
            if lim.yaw_lowpass_hz > 0.0:
                from scipy.signal import butter, filtfilt
                b, a_ = butter(2, lim.yaw_lowpass_hz, fs=rate_hz)
                yaw_target = filtfilt(b, a_, yaw_target, padtype="constant")
            ff = 0.0
        R = _attitude(zb, yaw_target, dt, lim.yaw_gain, math.radians(lim.yaw_rate_max_dps), ff)
        yaw = np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))
        # body rates and their rates: R^T R' is [w]x
        Rd = np.gradient(R, dt, axis=0)
        W = np.einsum("nji,njk->nik", R, Rd)
        w = 0.5 * np.stack([W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]], axis=1)
        wd = np.gradient(w, dt, axis=0)
        tau = wd * P.inertia + np.cross(w, w * P.inertia)
        thrust = P.mass * fn
        rotor_f = np.concatenate([thrust[:, None], tau], axis=1) @ P.A_inv.T
        omega = np.sqrt(np.maximum(rotor_f, 0.0) / P.kf)
        tilt = np.degrees(np.arccos(np.clip(zb[:, 2], -1.0, 1.0)))
        return dict(t=t, s=s, p=p, p_spline=p_spline, v=v, a=a, j=j, yaw=yaw, yaw_target=yaw_target, R=R,
                    xb=R[:, :, 0], w=w, w_dot=wd, tau=tau, thrust=thrust, f=f, rotor_f=rotor_f, omega=omega,
                    tilt_deg=tilt, speed=speed, dt=dt, **extra)

    def report(self, tr):
        """What the fit asks of the model, as lines of text."""
        P, lim = self.P, self.lim
        om = tr["omega"]
        dev = np.linalg.norm(tr["p"] - tr["p_spline"], axis=1)
        wn = np.degrees(np.linalg.norm(tr["w"], axis=1))
        return [
            f"path        s {self.s[0]:.1f} -> {self.s[-1]:.1f} m ({self.s[-1] - self.s[0]:.1f} m), from rest to rest",
            f"limits      thrust {lim.thrust_frac:.0%} of the ceiling ({self.A:.1f} m/s2, {self.A / G:.2f} g), "
            f"floor {lim.thrust_min:.2f} g, tilt {lim.tilt_max_deg:.0f} deg, v_max {lim.v_max:.0f} m/s, "
            f"path-rate {lim.rate_max_dps:.0f} deg/s, ends {lim.jerk_ends:.0f} m/s3; smoothing {lim.smooth_s:.2f} s "
            f"(>= {lim.smooth_m:.1f} m), low-pass {lim.lowpass_hz:.1f} Hz",
            f"time        {self.duration:.2f} s on the path (bang-bang, unsmoothed: {self._bb_time():.2f} s), "
            f"plus {lim.pad_s:.1f} s of hover at each end",
            f"speed       mean {np.mean(np.interp(np.linspace(0, self.duration, 2000), self.t, self.v)):.2f} m/s, "
            f"max {np.max(tr['speed']):.2f} m/s",
            f"off spline  the low-pass moves it median {np.median(dev) * 100:.1f} cm, max {np.max(dev) * 100:.1f} cm",
            f"accel       max {np.max(np.linalg.norm(tr['a'], axis=1)):.1f} m/s2; specific thrust max "
            f"{np.max(np.linalg.norm(tr['f'], axis=1)):.1f} m/s2, min upward {np.min(-tr['f'][:, 2]):.1f} m/s2; "
            f"jerk 95th pct {np.percentile(np.linalg.norm(tr['j'], axis=1), 95):.0f} m/s3",
            f"attitude    tilt max {np.max(tr['tilt_deg']):.1f} deg; body rate 95th pct {np.percentile(wn, 95):.0f}, "
            f"max {np.max(wn):.0f} deg/s (roll/pitch {np.degrees(np.max(np.linalg.norm(tr['w'][:, :2], axis=1))):.0f}, "
            f"yaw {np.degrees(np.max(np.abs(tr['w'][:, 2]))):.0f})",
            f"rotors      {np.min(om):.0f}-{np.max(om):.0f} rad/s of [{P.omega_min:.0f}, {P.omega_max:.0f}] "
            f"(peak {np.max(om) / P.omega_max:.0%} of the ceiling, {np.max(tr['rotor_f']) / P.f_max:.0%} of its thrust); "
            f"{'within the limits' if self.feasible(tr) else 'OUTSIDE the limits'}",
        ]

    def feasible(self, tr):
        om = tr["omega"]
        return bool(np.all(tr["rotor_f"] > 0.0) and np.min(om) >= self.P.omega_min - 1e-6
                    and np.max(om) <= self.P.omega_max + 1e-6)

    def _bb_time(self):
        dv = self.v_bb[1:] + self.v_bb[:-1]
        return float(np.sum(2.0 * np.diff(self.s) / np.maximum(dv, 1e-9)))


def fit(path, P, lim=None, s0=0.0, s1=None):
    """Time `path` (a course_path.CoursePath, or anything with s and pts tables) for model P, from
    rest at station s0 to rest at s1 (default: the path's own stop, s_end)."""
    lim = lim or Limits()
    s1 = float(getattr(path, "s_end", path.length) if s1 is None else s1)
    return Fit(path, P, lim, float(s0), s1)
