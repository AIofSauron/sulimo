"""The course spline timed for GOLLUM's simulator plant, with a budget left for the course law.
SIMULATOR ONLY: the plant's numbers are the stack's model and estimates, not a fit of Gollum at speed.

    P = gollum_timing.params()                       # the plant of a bench config (bench_gollum_line50.json)
    bud = gollum_timing.Budget(tilt_deg=45.0, thrust_mps2=21.25)
    f = gollum_timing.fit(path, P, bud)              # a timing.Fit; f.sample(), f.duration as tools/quad's
    print("\n".join(gollum_timing.report(f, f.sample(200.0), P, bud)))

What differs from tools/quad/timing.py's generic quadcopter (Alex's line50 was timed on that):

  drag    the plant's (native/sim/quad_plant.cpp, the stack's V5 vehicle model): kq |v_p| v_p in the
          body's plane and dz v_z along body z, kq 0.0493 1/m and dz 0.495 1/s -- 7.1 m/s^2 at 12 m/s
          level, against the generic model's isotropic 0.19 v + 0.0094 |v| v (3.6). The drag depends
          on the attitude, which depends on the thrust, so the profile is timed with the body z of the
          previous pass at every station (three passes; the last moves the time by milliseconds), and
          the sampled trajectory's thrust is solved for its own attitude by fixed point.
  budget  the thrust the line may ask is a share of the COURSE LAW's ceiling (`--course-thrust-max`, 25
          m/s^2 in the racing profile), not of the rotors': what is left is the law's, for the
          disturbances; the tilt is planned under the law's `--course-tilt-max-deg` (50) by the same
          kind of margin. The floor (0.7 g, the line's) is unchanged.
  rotors  Gollum's airframe (1.8 kg, 0.18 m arms, J 0.025/0.025/0.045, 0.016 N m per N, thrust to
          weight 4, the prop circle 0.27 m): only for the report's rotor and yaw-headroom figures and
          the clearance's radius; the plant's FC (ANGLE) and its throttle map are the law's to meet.

The geometry and the rest of the method are timing.py's (TOPP on the spline, smoothing, the
Gaussian low-pass); `Limits` carries them.
"""
import json
import math
import os
from dataclasses import dataclass

import numpy as np

import model
import timing

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "bench_gollum_line50.json")
G = timing.G
GV = timing.GV


class GollumParams(model.Params):
    """model.Params with the plant's own prop circle and drag (kq in the body's plane, dz along body z)."""
    radius_m: float = 0.27
    drag_kl: float = 0.0
    drag_kq: float = 0.0493
    drag_dz: float = 0.495

    @property
    def radius(self):
        return self.radius_m


# the two ends of the horizontal drag (tools/ros2/plant/gollum.yaml `fit: drag_horizontal`): the V5 model's quadratic
# the plant flies, and the linear Gollum's PQ1 flights measure at <= 2.5 m/s. Racing speed is an extrapolation of both.
# (name, kl, kq): kq None = the bench config's own (the V5 quadratic)
DRAG_ENDS = (("high", 0.0, None), ("low", 0.243, 0.0))
DRAG_NAMES = tuple(n for n, _, _ in DRAG_ENDS)


def params(bench=BENCH, drag="high"):
    """Gollum's plant (a bench config's sim.plant.airframe: tools/ros2/plant/gollum.yaml plus what
    bundle.py adds) as a model.Params: the rotor constants chosen so that k_f W_max^2 is the plant's
    rotor ceiling (twr x weight / 4), k_m / k_f its yaw_torque_m, k_f W_min^2 its idle thrust."""
    af = json.load(open(bench))["sim"]["plant"]["airframe"]
    fc = json.load(open(bench))["sim"]["plant"]["fc"]
    m, d, ct, rho = float(af["mass_kg"]), 0.2032, 0.098, 1.225
    cp = float(af["yaw_torque_m"]) * 2.0 * math.pi * ct / d          # k_m / k_f = cp D / (2 pi ct)
    kf = ct * rho * d ** 4 / (4.0 * math.pi ** 2)
    f_max = float(af["twr"]) * m * G / 4.0
    # the idle's thrust at v_ref, as the plant computes it: weight/4 (idle / o_hover)^exp
    us = 1000.0 + 1000.0 * float(af["hover_throttle"])
    o_h = fc["idle"] + (1.0 - fc["idle"]) * min(max((us - fc["min_check"]) / (2000.0 - fc["min_check"]), 0.0), 1.0)
    f_idle = m * G / 4.0 * (fc["idle"] / o_h) ** float(af["thrust_exp"])
    P = GollumParams(mass=m, arm=float(af["arm_m"]), inertia=[af["ixx"], af["iyy"], af["izz"]], prop_d=d, ct=ct, cp=cp,
                     rho=rho, omega_max=math.sqrt(f_max / kf), omega_min=math.sqrt(f_idle / kf),
                     tau_m=float(af["motor_tau_s"]), drag_lin=[0.0, 0.0, 0.0], drag_quad=float(af["drag_kq"]),
                     name="gollum (simulator plant)")
    kl, kq = next((kl, kq) for n, kl, kq in DRAG_ENDS if n == drag)
    P.radius_m, P.drag_dz = float(af["radius_m"]), float(af["drag_dz"])
    P.drag_kl = kl
    P.drag_kq = float(af["drag_kq"]) if kq is None else kq
    P.name = f"gollum (simulator plant, drag {drag})"
    return P


@dataclass
class Budget:
    """What the line may ask of the law, SI and degrees: the tilt cone and the specific thrust, each a
    share of the law's own cap (`--course-tilt-max-deg`, `--course-thrust-max`)."""
    tilt_deg: float = 45.0              # 90 % of the law's 50 deg
    thrust_mps2: float = 21.25          # 85 % of the law's 25 m/s^2
    thrust_min_g: float = 0.7           # the line's floor (handoff yaw at 9t), unchanged from line50
    law_tilt_deg: float = 50.0
    law_thrust_mps2: float = 25.0


def drag_acc(v, zb, kq, dz, kl=0.0):
    """The plant's drag force per unit mass, with the sign of the specific thrust's drag term (the
    thrust must supply it): (kl + kq |v_p|) v_p + dz (v . zb) zb, v_p = v less its body-z part. (N, 3)."""
    vz = np.einsum("ij,ij->i", v, zb)
    vp = v - vz[:, None] * zb
    return (kl + kq * np.linalg.norm(vp, axis=1))[:, None] * vp + dz * vz[:, None] * zb


class GollumFit(timing.Fit):
    """timing.Fit with the plant's attitude-dependent drag: the profile is passed with every station's
    body z from the previous pass (the first pass: body z against the drag-free thrust)."""

    PASSES = 3

    def __init__(self, path, P, lim, s0, s1):
        self._zb = None
        super().__init__(path, P, lim, s0, s1)
        self.durations = [self.duration]
        for _ in range(self.PASSES - 1):
            self._zb = self._zb_of_profile()
            self.v_cap = self._caps()
            self.v_mvc = self._mvc()
            self.v_bb = self._passes(self.v_mvc)
            self.v = self._passes(self._smooth()) if lim.repass else self._smooth()
            dv = self.v[1:] + self.v[:-1]
            self.t = np.concatenate([[0.0], np.cumsum(2.0 * np.diff(self.s) / np.maximum(dv, 1e-9))])
            self.duration = float(self.t[-1])
            self.durations.append(self.duration)

    def _zb_of_profile(self):
        """Body z at every station of the current profile (u from x's slope), the drag at its own body z
        by fixed point (four steps)."""
        x = self.v ** 2 / self.en2
        u = np.gradient(x, self.s) / 2.0
        a = u[:, None] * self.e + x[:, None] * self.d2
        v = np.sqrt(np.maximum(x, 0.0))[:, None] * self.e
        f = a - GV
        for _ in range(4):
            zb = -f / np.linalg.norm(f, axis=1)[:, None]
            f = a - GV + drag_acc(v, zb, self.P.drag_kq, self.P.drag_dz, self.P.drag_kl)
        return -f / np.linalg.norm(f, axis=1)[:, None]

    def _c(self, idx, x):
        e, d2 = self.e[idx], self.d2[idx]
        sx = np.sqrt(np.maximum(x, 0.0))
        v = sx[..., None] * e
        if self._zb is None:
            # the first pass: body z against the drag-free thrust at this speed with no acceleration
            f0 = x[..., None] * d2 - GV
            zb = -f0 / np.linalg.norm(f0, axis=-1)[..., None]
        else:
            zb = self._zb[idx]
        zb = np.broadcast_to(zb, v.shape)
        return x[..., None] * d2 - GV + drag_acc(v.reshape(-1, 3), zb.reshape(-1, 3), self.P.drag_kq,
                                                 self.P.drag_dz, self.P.drag_kl).reshape(v.shape)

    def _specific_thrust(self, a, v):
        f = a - GV
        for _ in range(6):
            zb = -f / np.linalg.norm(f, axis=1)[:, None]
            f = a - GV + drag_acc(v, zb, self.P.drag_kq, self.P.drag_dz, self.P.drag_kl)
        return f


def limits(bud, P, smooth_s=0.15, **kw):
    """timing.Limits for a budget: thrust_frac is the budget over the rotors' ceiling per unit mass."""
    return timing.Limits(thrust_frac=bud.thrust_mps2 / (4.0 * P.f_max / P.mass), thrust_min=bud.thrust_min_g,
                         tilt_max_deg=bud.tilt_deg, smooth_s=smooth_s, **kw)


def fit(path, P, bud=None, lim=None, s0=0.0, s1=None):
    bud = bud or Budget()
    lim = lim or limits(bud, P)
    s1 = float(getattr(path, "s_end", path.length) if s1 is None else s1)
    return GollumFit(path, P, lim, float(s0), s1)


def battery_check(P, bud, bench=BENCH, v_low=None):
    """The throttle the budget's thrust needs at the pack's low end, against the law's max_throttle: the
    sequence scales the hover throttle by v_ref / V (v_exp 1), the law's thrust map is throttle^exp, and
    the plant's motor output is idle + (1 - idle) x the stick past min_check, scaled by V / v_ref."""
    b = json.load(open(bench))
    af, fc, cfg, seq = b["sim"]["plant"]["airframe"], b["sim"]["plant"]["fc"], b["guidance"]["cfg"], b["seq"]
    v_low = v_low or 3.0 * af["cells"]                  # the racing profile's min_cell_v 3.0
    u_h = seq["hover_throttle"] * (seq["hover_v_ref"] / v_low) ** seq["hover_v_exp"]
    u = u_h * (bud.law_thrust_mps2 / G) ** (1.0 / cfg["course_thrust_exp"])

    def out(thr):
        us = 1000.0 + 1000.0 * thr
        return fc["idle"] + (1.0 - fc["idle"]) * min(max((us - fc["min_check"]) / (2000.0 - fc["min_check"]), 0.0), 1.0)
    o_h = out(af["hover_throttle"])
    deliv = G * (out(min(u, cfg["max_throttle"])) * (v_low / af["v_ref"]) / o_h) ** af["thrust_exp"]
    deliv = min(deliv, 4.0 * P.f_max / P.mass)
    return dict(v_low=v_low, throttle_for_law_max=round(u, 3), max_throttle=cfg["max_throttle"],
                delivered_mps2=round(deliv, 2), law_thrust_max=bud.law_thrust_mps2)


def report(f, tr, P, bud):
    """What the timed line asks of Gollum and of the law's budget, as lines of text."""
    pad = (tr["t"] >= f.lim.pad_s) & (tr["t"] <= tr["t"][-1] - f.lim.pad_s)
    fn = np.linalg.norm(tr["f"], axis=1)[pad]
    tilt = tr["tilt_deg"][pad]
    w = np.degrees(np.linalg.norm(tr["w"][:, :2], axis=1))[pad]
    rf = tr["rotor_f"][pad]
    hor = np.hypot(tr["f"][pad, 0], tr["f"][pad, 1])
    vert = -tr["f"][pad, 2]
    cone = vert * math.tan(math.radians(bud.law_tilt_deg))
    return [
        f"time        {f.duration:.2f} s on the path (passes: {', '.join(f'{d:.2f}' for d in f.durations)}), "
        f"top speed {np.max(tr['speed']):.2f} m/s, mean {f.s[-1] / f.duration:.2f} m/s",
        f"tilt        max {tilt.max():.1f} deg, p99 {np.percentile(tilt, 99):.1f}, p95 {np.percentile(tilt, 95):.1f} "
        f"(planned under {bud.tilt_deg:g}; the law's cap {bud.law_tilt_deg:g}); the horizontal thrust's share of the "
        f"law's cone at that vertical: max {np.max(hor / cone):.0%}, p95 {np.percentile(hor / cone, 95):.0%}",
        f"thrust      specific max {fn.max():.2f} m/s^2, p99 {np.percentile(fn, 99):.2f} (budget {bud.thrust_mps2:g}, "
        f"{fn.max() / bud.law_thrust_mps2:.0%} of the law's {bud.law_thrust_mps2:g}); min upward {vert.min():.2f} m/s^2",
        f"body rate   roll/pitch p95 {np.percentile(w, 95):.0f}, max {w.max():.0f} deg/s",
        f"rotors      {rf.min():.2f}-{rf.max():.2f} N of [{P.f_min:.2f}, {P.f_max:.2f}] "
        f"({rf.max() / P.f_max:.0%} of the ceiling at most)",
    ]
