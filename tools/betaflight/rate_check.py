#!/usr/bin/env python3
"""The plant flown by the real Betaflight in RATE (acro): does a stick step give the rate the drone's rate
profile says, and how fast? Reads lockstep_fly --script steps' CSV against a --rate SITL directory.

    lockstep_fly --script steps --plant tools/ros2/plant/gollum_plant.yaml --start-alt-m 20 --out STEPS.csv
    python3 tools/betaflight/rate_check.py STEPS.csv

The expected rate is Betaflight 4.4's BETAFLIGHT rates (rc_rate, super rate, expo 0, deadband 0: Gollum's rate
profile 0, onboard/fc_config/gollum), the body's true rate the plant's. Bar: the held rate within 10 % of the
curve's, 63 % of it reached within 0.10 s of the stick. Exit 1 on a miss.
"""
import sys
import numpy as np
import pandas as pd

RATES = {"roll": (55, 75), "pitch": (55, 75), "yaw": (57, 70)}    # rc_rate, srate (Gollum's rate profile 0)


def curve(stick, rc_rate, srate):
    """deg/s for a stick in [-1, 1] (rc.c applyBetaflightRates, expo 0)."""
    r = 200.0 * rc_rate / 100.0 * stick
    return r / min(max(1.0 - abs(stick) * srate / 100.0, 0.01), 1.0)


d = pd.read_csv(sys.argv[1])
ok = True
for axis, col, rate in (("roll", "p_dps", "roll_s"), ("pitch", "q_dps", "pitch_s"), ("yaw", "r_dps", "yaw_s")):
    on = d[d[rate].abs() > 1e-6]
    if on.empty:
        print(f"{axis}: no step in the file"); ok = False; continue
    t0, t1, stick = on.t.iloc[0], on.t.iloc[-1], on[rate].iloc[0]
    want = curve(stick, *RATES[axis])
    w = d[(d.t >= t0) & (d.t <= t1)]
    held = w[w.t >= t1 - 0.5][col].mean()
    sign = np.sign(held) if held else 1.0                 # the FC's sign convention (pitch: stick forward is nose down)
    rise = w[w[col] * sign >= 0.63 * abs(want)]
    t63 = rise.t.iloc[0] - t0 if not rise.empty else float("inf")
    err = abs(abs(held) - abs(want)) / abs(want)
    good = err <= 0.10 and t63 <= 0.10
    ok &= good
    print(f"{axis:5s} stick {stick:+.2f}: curve {want:6.2f} deg/s, held {held:+7.2f} ({err * 100:4.1f} % off), "
          f"63 % in {t63 * 1000:5.0f} ms  {'PASS' if good else 'FAIL'}")
sys.exit(0 if ok else 1)
