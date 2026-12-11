# per second over COURSE: |truth - reference| (tracking) and |estimate - truth| (the estimator); then the estimator
# by distance from the nearest gate. Bar (the gate's 0.479 m margin is shared with the tracking): the horizontal p95
# within 2 m of a gate <= 0.30 m. Exit 1 on a miss.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root, course_map; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import csv, json, sys
import numpy as np
B = sys.argv[1]
C = list(csv.DictReader(open(f"{HOME}/runs/{B}/csv/course.csv")))
tc = np.array([float(x["t_mono_s"]) for x in C]); xd = np.array([[float(x[k]) for k in ("x_d_n", "x_d_e", "x_d_d")] for x in C])
R = list(csv.DictReader(open(f"{HOME}/truth_{B}.csv")))
T = [x for x in R if x["src"] == "truth"]; E = [x for x in R if x["src"] == "est"]
tt = np.array([float(x["t"]) for x in T]); P = np.array([[float(x[k]) for k in ("pn", "pe", "pd")] for x in T])
te = np.array([float(x["t"]) for x in E]); PE = np.array([[float(x[k]) for k in ("pn", "pe", "pd")] for x in E])
for t0 in np.arange(tc[0], tc[-1], 1.0):
    m = (tt >= t0) & (tt < t0 + 1)
    if not m.any(): continue
    r = np.stack([np.interp(tt[m], tc, xd[:, i]) for i in range(3)], 1)
    pe = np.stack([np.interp(tt[m], te, PE[:, i]) for i in range(3)], 1)
    print(f"t+{t0 - tc[0]:5.1f}  track {np.linalg.norm(P[m] - r, axis=1).max():5.2f} m   est-truth {np.linalg.norm(pe - P[m], axis=1).max():5.2f} m   ref N {r[0,0]:6.1f} E {r[0,1]:5.1f}")
m = (tt >= tc[0]) & (tt <= tc[-1])
d = np.stack([np.interp(tt[m], te, PE[:, i]) for i in range(3)], 1) - P[m]
h, v = np.linalg.norm(d[:, :2], axis=1), np.abs(d[:, 2])
print(f"summary: est-truth over COURSE, horizontal median {np.median(h):.3f} p95 {np.percentile(h, 95):.3f} max {h.max():.3f} m; "
      f"vertical median {np.median(v):.3f} p95 {np.percentile(v, 95):.3f} max {v.max():.3f} m")
G = np.unique([g["opening_centre_ned"] for g in json.load(open(course_map(HOME)))["gates"]], axis=0)
dist = np.min(np.linalg.norm(P[m][:, None, :] - G[None], axis=2), axis=1)
for lab, k in (("within 2 m of a gate", dist < 2), ("2-5 m", (dist >= 2) & (dist < 5)), ("over 5 m", dist >= 5)):
    if k.any():
        print(f"  {lab:20s} horizontal median {np.median(h[k]):.3f} p95 {np.percentile(h[k], 95):.3f}, vertical p95 {np.percentile(v[k], 95):.3f} m")
p95 = np.percentile(h[dist < 2], 95)
print(f"summary: {B} the estimate's horizontal p95 within 2 m of a gate {p95:.3f} m (bar <= 0.30)  {'PASS' if p95 <= 0.30 else 'FAIL'}")
sys.exit(0 if p95 <= 0.30 else 1)
