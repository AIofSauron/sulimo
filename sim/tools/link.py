# the FC link over COURSE (fc_link_node against the Betaflight SITL): the poll rates achieved, the MSP round trip,
# the longest silence of the IMU stream, and the sticks' delay to the FC (the throttle sent vs the FC's own channel 3)
#   link.py B            bar: IMU >= 190 Hz, attitude >= 45 Hz, round trip p99 < 10 ms, IMU gap < 50 ms, sticks < 60 ms
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import numpy as np
import pandas as pd
B = sys.argv[1]
d = lambda n: pd.read_csv(f"{HOME}/runs/{B}/csv/{n}.csv")
cmd, imu, att, rc = d("cmd"), d("fc_imu"), d("fc_attitude"), d("fc_rc")
c = cmd[cmd.phase == "COURSE"]
t0, t1 = c.t_mono_s.iloc[0], c.t_mono_s.iloc[-1]
win = lambda x: x[(x.t_mono_s >= t0) & (x.t_mono_s <= t1)]
imu, att, rcw = win(imu), win(att), win(rc)
rt = (imu.t_mono_s - imu.t_sent) * 1000.0
gap = np.diff(imu.t_mono_s.to_numpy()).max() * 1000.0
hz = lambda x: (len(x) - 1) / (x.t_mono_s.iloc[-1] - x.t_mono_s.iloc[0])
# the sticks' delay: the shift that best lays the throttle sent (us) on the FC's channel 3, 0-200 ms in 2 ms steps
us = 1000.0 + 1000.0 * c.throttle.to_numpy()
tc = c.t_mono_s.to_numpy()
best = min(((np.mean(np.abs(np.interp(rcw.t_mono_s.to_numpy() - s, tc, us) - rcw.fn3.to_numpy())), s)
            for s in np.arange(0.0, 0.2, 0.002)))
res = {"IMU": (hz(imu), ">=", 190), "attitude": (hz(att), ">=", 45), "round trip p99 ms": (np.percentile(rt, 99), "<", 10),
       "IMU gap ms": (gap, "<", 50), "sticks ms": (best[1] * 1000.0, "<", 60)}
ok = True
for k, (v, op, bar) in res.items():
    good = v >= bar if op == ">=" else v < bar
    ok &= good
    print(f"{B} {k:18s} {v:8.2f}  (bar {op} {bar})  {'PASS' if good else 'FAIL'}")
print(f"{B} round trip median {np.median(rt):.2f} ms; RC read at {hz(rcw):.1f} Hz; the throttle's fit after the shift "
      f"{best[0]:.1f} us mean |error|")
sys.exit(0 if ok else 1)
