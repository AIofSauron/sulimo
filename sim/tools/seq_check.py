# the sequence of a full-stack run (events.txt) against what se3 in RATE must do: the phases in order, PREFLIGHT's ACRO
# check against the SITL, COURSE entered at the table's start (the TRUE position against the table's first row), LAND on
# the end of the table; and how long each phase took (the pad, the takeoff and the hover before the course)
#   seq_check.py B        bar: the phases in order, ACRO PASS, the entry within 0.3 m of the table's start, LAND on the stop
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import re, sys
import numpy as np
import pandas as pd
B = sys.argv[1]
ev = open(f"{HOME}/runs/{B}/events.txt", encoding="utf-8", errors="replace").read().splitlines()
phases = [(float(m.group(1)), m.group(2), m.group(3)) for m in
          (re.match(r"\s*([\d.]+)\s+phase\s+(\w+)\s*(.*)", x) for x in ev) if m]
want = ["PREFLIGHT", "WAIT_ARM", "ARMED_IDLE", "RAMP", "TAKEOFF", "HOVER", "COURSE", "LAND", "SETTLE"]
got = [p[1] for p in phases]
order_ok = [p for p in got if p in want][:len(want)] == want[1:] or [p for p in got if p in want][:len(want)] == want
acro = any("PASS ACRO" in x for x in ev)
land = next((p[2] for p in phases if p[1] == "LAND"), "")
land_ok = "stop reached" in land
t = {p[1]: p[0] for p in phases}
off = float("inf")                                 # no COURSE (a run that never got there): the entry fails
try:
    c = pd.read_csv(f"{HOME}/runs/{B}/csv/course.csv")
    tr = pd.read_csv(f"{HOME}/truth_{B}.csv"); tr = tr[tr.src == "truth"]
    t0 = c.t_mono_s.iloc[0]
    p_true = np.array([np.interp(t0, tr.t, tr[k]) for k in ("pn", "pe", "pd")])
    off = float(np.linalg.norm(p_true - c[["x_d_n", "x_d_e", "x_d_d"]].iloc[0].to_numpy()))
except (OSError, IndexError):
    pass
dur = lambda a, b: t[b] - t[a] if a in t and b in t else float("nan")
print(f"{B} phases: {' > '.join(got)}")
print(f"{B} times: pad (ARMED_IDLE to TAKEOFF) {dur('ARMED_IDLE', 'TAKEOFF'):.1f} s, takeoff {dur('TAKEOFF', 'HOVER'):.1f} s, "
      f"hover {dur('HOVER', 'COURSE'):.1f} s, course {dur('COURSE', 'LAND'):.1f} s, land {dur('LAND', 'SETTLE'):.1f} s")
res = [("the phases in order", order_ok, ""), ("PREFLIGHT's ACRO check", acro, ""),
       ("COURSE entered at the table's start", off <= 0.3, f"{off:.2f} m (bar 0.3)"), ("LAND on the stop", land_ok, land)]
for k, ok, note in res:
    print(f"{B} {k:38s} {'PASS' if ok else 'FAIL'}  {note}")
sys.exit(0 if all(r[1] for r in res) else 1)
