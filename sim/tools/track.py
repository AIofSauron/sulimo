# true tracking error over COURSE: the truth less the reference se3 tracked (course.csv x_d)
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import csv, sys
import numpy as np
for B in sys.argv[1:]:
    C = list(csv.DictReader(open(f"{HOME}/runs/{B}/csv/course.csv")))
    tc = np.array([float(x["t_mono_s"]) for x in C])
    xd = np.array([[float(x[k]) for k in ("x_d_n", "x_d_e", "x_d_d")] for x in C])
    T = [x for x in csv.DictReader(open(f"{HOME}/truth_{B}.csv")) if x["src"] == "truth"]
    tt = np.array([float(x["t"]) for x in T]); P = np.array([[float(x[k]) for k in ("pn", "pe", "pd")] for x in T])
    k = (tt >= tc[0]) & (tt <= tc[-1])
    r = np.stack([np.interp(tt[k], tc, xd[:, i]) for i in range(3)], 1)
    e = P[k] - r
    n = np.linalg.norm(e, axis=1)
    print(f"{B}: COURSE {tc[-1] - tc[0]:5.1f} s | |e| rms {np.sqrt(np.mean(n**2)):.3f} p95 {np.percentile(n, 95):.3f} max {n.max():.3f} m | vertical rms {np.sqrt(np.mean(e[:, 2]**2)):.3f} | horizontal rms {np.sqrt(np.mean(e[:, 0]**2 + e[:, 1]**2)):.3f}")
