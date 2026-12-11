# every crossing of a gate's plane by the TRUE position, and where in the opening it went
# (opening half-size 0.749 m, the prop circle 0.27 m: inside if both offsets < 0.479 m)
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root, course_map; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, sys
import numpy as np
import pandas as pd
gates = json.load(open(course_map(HOME)))["gates"]
d = pd.read_csv(sys.argv[1]); tr = d[d.src == "truth"].sort_values("t")
P = tr[["pn", "pe", "pd"]].to_numpy(); T = tr.t.to_numpy()
names = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6", 6: "7", 7: "8", 8: "9t", 9: "9b", 10: "10"}
ev = []
for g in gates:
    c, a = np.array(g["opening_centre_ned"]), np.array(g["through_axis_ned"])
    lat = np.array([-a[1], a[0], 0.0]) / np.hypot(a[0], a[1])
    s = (P - c) @ a
    for k in np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]:
        u = s[k] / (s[k] - s[k + 1]); p = P[k] + u * (P[k + 1] - P[k])
        y, z = (p - c) @ lat, -(p - c)[2]
        if abs(y) < 3 and abs(z) < 3:
            ok = "inside" if max(abs(y), abs(z)) < 0.479 else ("CLIPS FRAME" if max(abs(y), abs(z)) < 0.749 + 0.27 else "MISSED")
            ev.append((T[k] - T[0], names.get(g["gate_id"], str(g["gate_id"])), "fwd" if s[k] < 0 else "back", y, z, ok))
for e in sorted(ev):
    print(f"{e[0]:6.1f} s  gate {e[1]:3s} {e[2]:4s} lateral {e[3]:+.2f} m  vertical {e[4]:+.2f} m  {e[5]}")
# the forward crossings of the 11 physical gates (the map's lap-2 ids repeat them): margin = 0.479 m less the larger offset
fwd = [e for e in ev if e[2] == "fwd" and e[1] in names.values()]
if fwd:
    m = min(fwd, key=lambda e: 0.479 - max(abs(e[3]), abs(e[4])))
    print(f"summary: {len(fwd)} forward crossings, {sum(e[5] == 'inside' for e in fwd)} inside, "
          f"least margin {0.479 - max(abs(m[3]), abs(m[4])):+.2f} m at gate {m[1]} ({m[0]:.1f} s)")
