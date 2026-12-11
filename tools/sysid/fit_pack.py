#!/usr/bin/env python3
"""The pack's two branches from the logged flights (docs/architecture/simulator.md
§3.5, §6.2): native/sim/battery.hpp's pack driven by each run's own current, against its voltage.

    python3 -s tools/sysid/fit_pack.py gollum/0154_auto gollum/0159_auto ... [--held-out gollum/0185_auto]
        [--meter-scale 1.08] [--capacity 5.0] [--tau 15]

    V = 6 U_0(E) - R_0 I - v_1,   v_1' = (R_1 I - v_1) / tau_1,   E' = V I / (6 C)

I is the true pack current, the FC meter's reading (csv/fc_battery.csv, polled at 1 Hz) over its scale
(the plant file's current_meter_scale); V the FC's voltage. U_0 is Bauersfeld 2022's cell curve
(battery.cpp). Each run starts at rest before the arm: v_1 = R_1 I and E where 6 U_0(E) - (R_0 + R_1) I
is the voltage there. For a given tau_1, R_0 and R_1 are linear least squares over every fit run's flight
(arm to the last reading), reported with each run's RMS and, held out, the same pack on --held-out.

tau_1 is not identifiable on the fit runs (Gollum's finals build: flights of 13-47 s): the residual is
flat over the spec's prior range, 3-30 s, and falls slowly past it as a longer branch mimics a steeper
U_0, so the profile is printed and --tau is Neel's measured 8-20 s's middle. C is the charger's 5.0 Ah,
for the same reason: the flights draw a few percent of it.
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "betaflight"))
import replay_sticks  # noqa: E402

CELLS = 6


def cell_ocv(e):
    return 4.2 - 0.1102178 * e + 0.0103368 * e * e - 4.3778e-4 * e * e * e


def energy_at_ocv(v):
    lo, hi = 0.0, 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if cell_ocv(mid) > v:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load(name, scale):
    """(t, I true, V) from 0.5 s before the arm to the last reading, and the rest (V, I) before it"""
    run = name if os.path.isdir(name) else os.path.join(replay_sticks.flightlogs_root(), name)
    est = replay_sticks.read_csv(os.path.join(run, "csv", "est.csv"))
    t_arm = float(next(x["t_mono_s"] for x in est if x["armed"] == "1"))
    bat = replay_sticks.read_csv(os.path.join(run, "csv", "fc_battery.csv"))
    t = np.array([float(x["t_mono_s"]) for x in bat]) - t_arm
    i = np.array([float(x["amps"]) for x in bat]) / scale
    v = np.array([float(x["voltage_v"]) for x in bat])
    pre, fly = t < -0.5, t >= -0.5
    return os.path.basename(run), t[fly], i[fly], v[fly], v[pre].mean(), i[pre].mean()


def basis(run, tau, cap, r_sum):
    """For one run: the columns of V in R_0 and R_1 and the rest, given tau_1, C and the rest's R_0 + R_1.
    V = U - R_0 I - R_1 x with x' = (I - x) / tau, x(0) = I_rest; U = 6 U_0(E). E follows the logged
    power (V I, the measured V), so it is the same for every R."""
    _, t, i, v, v_rest, i_rest = run
    e = energy_at_ocv((v_rest + r_sum * i_rest) / CELLS)
    x, u, xs = i_rest, [], []
    for k in range(len(t)):
        if k:
            dt = t[k] - t[k - 1]
            x += (i[k - 1] - x) * (1.0 - np.exp(-dt / tau))
            e += v[k - 1] * i[k - 1] * dt / (CELLS * cap * 3600.0)
        u.append(CELLS * cell_ocv(e))
        xs.append(x)
    return np.array(u), np.c_[-i, -np.array(xs)]


def fit_r(runs, tau, cap, r_sum):
    us, A, V = [], [], []
    for r in runs:
        u, a = basis(r, tau, cap, r_sum)
        us.append(u), A.append(a), V.append(r[3])
    u, A, V = np.concatenate(us), np.vstack(A), np.concatenate(V)
    coef, *_ = np.linalg.lstsq(A, V - u, rcond=None)
    return coef, float(np.sqrt(np.mean((u + A @ coef - V) ** 2)))


def rms(run, r0, r1, tau, cap):
    u, a = basis(run, tau, cap, r0 + r1)
    return float(np.sqrt(np.mean((u + a @ np.array([r0, r1]) - run[3]) ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="fit runs, relative to the flight logs root (e.g. gollum/0159_auto) or paths")
    ap.add_argument("--held-out", action="append", default=[], help="runs scored with the fitted pack (repeatable)")
    ap.add_argument("--meter-scale", type=float, default=1.08, help="the FC meter's reading over the true current")
    ap.add_argument("--capacity", type=float, default=5.0, help="the pack's Ah (the charger's)")
    ap.add_argument("--tau", type=float, default=15.0, help="tau_1, s (Neel's 8-20 s; not identifiable here)")
    a = ap.parse_args()
    runs = [load(r, a.meter_scale) for r in a.runs]
    cap = a.capacity

    def fit(tau):
        r_sum = 0.096
        for _ in range(3):   # the rest's state depends on R_0 + R_1: iterate to the fixed point
            (r0, r1), res = fit_r(runs, tau, cap, r_sum)
            r_sum = r0 + r1
        return r0, r1, res

    print("tau_1's profile: " + "; ".join("%g s R_0 %.3f R_1 %.3f RMS %.4f V" % ((t,) + fit(t))
                                          for t in (3, 5, 10, 15, 20, 30, 50, 100)))
    tau = a.tau
    r0, r1, res = fit(tau)
    print("fit_pack: %d runs; R_0 %.4f ohm, R_1 %.4f ohm at tau_1 %g s, %.1f Ah; RMS %.3f V (meter scale %.2f)" % (
        len(runs), r0, r1, tau, cap, res, a.meter_scale))
    for r in runs:
        print("  %s: %.0f s, %.1f A mean: RMS %.3f V (the earlier 0.061 / 0.035 / 12 s: %.3f V)" % (
            r[0], r[1][-1], r[2].mean(), rms(r, r0, r1, tau, cap), rms(r, 0.061, 0.035, 12.0, 5.0)))
    for name in a.held_out:
        r = load(name, a.meter_scale)
        print("  held out %s: %.0f s, %.1f A mean: RMS %.3f V (the earlier: %.3f V)" % (
            r[0], r[1][-1], r[2].mean(), rms(r, r0, r1, tau, cap), rms(r, 0.061, 0.035, 12.0, 5.0)))


if __name__ == "__main__":
    main()
