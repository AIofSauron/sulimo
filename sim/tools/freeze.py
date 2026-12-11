# the SITL's stalls: stretches where the four motor outputs stay identical (armed) for >= 10 ms
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys
import numpy as np
for B in sys.argv[1:]:
    M = np.loadtxt(f"{HOME}/truth_{B}.motors.csv", delimiter=",", skiprows=1)
    M = M[M[:, 1:5].sum(1) > 0.3]
    same = np.all(np.abs(np.diff(M[:, 1:5], axis=0)) < 1e-9, axis=1)
    runs, n, t0 = [], 0, 0
    for i, s in enumerate(same):
        if s:
            if n == 0: t0 = M[i, 0]
            n += 1
        else:
            if n >= 10: runs.append((n, t0))
            n = 0
    runs.sort(reverse=True)
    print(f"{B}: {len(runs)} freezes >= 10 ms; longest {[f'{n} ms at {t:.2f}' for n, t in runs[:5]]}")
