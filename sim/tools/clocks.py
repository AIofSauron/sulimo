# the two records of a run on one clock? rec_truth.py stamps /est/state by its header; the logger writes the same
# estimate to est.csv on the session clock. The shift that best lays one on the other is their clock offset: every
# truth-against-log tool here (track, esterr, fixes, link) joins the two on time.
#   clocks.py B          bar: |offset| <= 5 ms, and the two estimates the same to 1 cm there
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import numpy as np
import pandas as pd
B = sys.argv[1]
r = pd.read_csv(f"{HOME}/truth_{B}.csv"); r = r[r.src == "est"].sort_values("t")
e = pd.read_csv(f"{HOME}/runs/{B}/csv/est.csv").sort_values("t_mono_s")
t0, t1 = max(r.t.iloc[0], e.t_mono_s.iloc[0]) + 1, min(r.t.iloc[-1], e.t_mono_s.iloc[-1]) - 1
tq = np.arange(t0, t1, 0.01)
fit = lambda s: np.median(np.linalg.norm(np.stack([np.interp(tq, r.t, r[k]) - np.interp(tq - s, e.t_mono_s, e[j])
                                                   for k, j in (("pn", "px"), ("pe", "py"), ("pd", "pz"))], 1), axis=1))
shifts = np.arange(-0.05, 0.0501, 0.001)
cost = [fit(s) for s in shifts]
s = shifts[int(np.argmin(cost))]
ok = abs(s) <= 0.005 and min(cost) <= 0.01
print(f"{B}: the logger's est.csv against rec_truth's /est/state over {t1 - t0:.0f} s: best offset {s * 1000:+.0f} ms, "
      f"median difference there {min(cost) * 1000:.1f} mm (at 0: {fit(0.0) * 1000:.1f} mm)  {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
