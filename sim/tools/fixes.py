# every sighting the estimator was offered (mapgate.csv) against the TRUTH: the camera (the plant's pose at the
# sighting's t_cap and the lever arm) to the matched opening's centre, in the BODY frame as mapgate logs it (az + right,
# el + DOWN, the mount's tilt taken out: measured against the truth on 0050, 0.04 / 0.07 deg median). Per method and range bin: the
# range error, the direction error (the angle between the measured and the true ray); and the time shift that best
# lays the measurements on the truth (t_cap's error: the ESKF rewinds to t_cap).
#   fixes.py B [BUNDLE.json]      bundle: the lever arm (default the run's own). Bar: accepted rays median
#   <= 0.5 deg, <= 3 % of them over 10 deg, ranged fixes past 3 m median <= 3 %, t_cap within 10 ms
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root, course_map; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, math, sys
import numpy as np
import pandas as pd

B = sys.argv[1]
b = json.load(open(sys.argv[2] if len(sys.argv) > 2 else f"{HOME}/runs/{B}/bundle.json"))
lever = np.array(b["est"]["cam_offset"])
gates = {str(g["lap_gate"]): np.array(g["opening_centre_ned"]) for g in
         json.load(open(course_map(HOME)))["gates"]}
m = pd.read_csv(f"{HOME}/runs/{B}/csv/mapgate.csv")
m = m[m.gate.astype(str).isin(gates) & np.isfinite(m.az_deg) & np.isfinite(m.el_deg)].copy()
t = pd.read_csv(f"{HOME}/truth_{B}.csv"); t = t[t.src == "truth"].sort_values("t")
tt = t.t.to_numpy()
P, E = t[["pn", "pe", "pd"]].to_numpy(), np.unwrap(t[["roll", "pitch", "yaw"]].to_numpy(), axis=0)


def R(r, p, y):                       # FRD to NED, ZYX
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


def truth_ray(tc, gate):
    """The true body-frame vector (forward, right, down) from the camera to the opening at times tc."""
    p = np.stack([np.interp(tc, tt, P[:, i]) for i in range(3)], 1)
    e = np.stack([np.interp(tc, tt, E[:, i]) for i in range(3)], 1)
    out = np.empty((len(tc), 3))
    for k in range(len(tc)):
        Rb = R(*e[k])
        cam = p[k] + Rb @ lever
        out[k] = Rb.T @ (gates[gate[k]] - cam)
    return out


def meas_ray(r):
    az, el = np.radians(r.az_deg.to_numpy()), np.radians(r.el_deg.to_numpy())
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)   # body: az + right, el + down


def errors(df, shift=0.0):
    v = truth_ray(df.t_cap.to_numpy() + shift, df.gate.astype(str).to_numpy())
    u = meas_ray(df)
    ang = np.degrees(np.arccos(np.clip(np.sum(u * v / np.linalg.norm(v, axis=1)[:, None], axis=1), -1, 1)))
    return ang, df.range_m.to_numpy() - np.linalg.norm(v, axis=1), np.linalg.norm(v, axis=1)


acc = m[m.accepted == 1]
shifts = np.arange(-0.15, 0.1501, 0.005)
cost = [np.median(errors(acc, s)[0]) for s in shifts]
best = shifts[int(np.argmin(cost))]
print(f"{B}: {len(m)} sightings offered, {len(acc)} accepted; the truth's best time shift on the accepted rays "
      f"{best * 1000:+.0f} ms (median direction error {min(cost):.2f} deg there, {cost[len(shifts) // 2]:.2f} at 0)")
ang, dr, rng = errors(m)
m["ang"], m["dr"], m["rng"] = ang, dr, rng
m["bin"] = pd.cut(m.rng, [0, 3, 6, 10, 15, 100], labels=["0-3", "3-6", "6-10", "10-15", "15+"])
ranged = m[(m.bearing == 0) & np.isfinite(m.range_m)]
print("ranged fixes, accepted only: range error % (median |e|, p95 |e|) and direction error deg (median, p95), by true range")
for lab, g in ranged[ranged.accepted == 1].groupby("bin", observed=True):
    pe = np.abs(g.dr / g.rng) * 100
    print(f"  {lab:6s} n {len(g):5d}  range {np.median(pe):5.1f} % {np.percentile(pe, 95):6.1f} %   "
          f"direction {np.median(g.ang):5.2f} {np.percentile(g.ang, 95):6.2f} deg")
print("by method (all offered): n, accepted %, direction median / p95 deg, range |e| median %")
for meth, g in m.groupby("method"):
    if len(g) < 20: continue
    pe = np.abs(g.dr / g.rng) * 100 if (g.bearing == 0).any() else pd.Series([np.nan])
    print(f"  {meth:32s} {len(g):5d} {100 * g.accepted.mean():5.1f} %  {np.median(g.ang):6.2f} {np.percentile(g.ang, 95):7.2f}   "
          f"{np.nanmedian(pe):5.1f} %")
a_ang = errors(acc)[0]
bad = acc[a_ang > 10]
print(f"accepted rays over 10 deg off the truth: {len(bad)} of {len(acc)} ({100 * len(bad) / max(len(acc), 1):.1f} %), by method: "
      + ", ".join(f"{k} {v}" for k, v in bad.method.value_counts().items()))
far = ranged[(ranged.accepted == 1) & (ranged.rng > 3)]
res = {"accepted rays, median deg": (float(np.median(a_ang)), 0.5), "accepted rays over 10 deg, %": (100 * len(bad) / max(len(acc), 1), 3.0),
       "ranged fixes past 3 m, median range %": (float(np.median(np.abs(far.dr / far.rng)) * 100), 3.0),
       "t_cap's best shift, |ms|": (abs(best) * 1000, 10.0)}
ok = all(v <= bar for v, bar in res.values())
for k, (v, bar) in res.items():
    print(f"{B} {k:40s} {v:7.2f}  (bar <= {bar:g})  {'PASS' if v <= bar else 'FAIL'}")
sys.exit(0 if ok else 1)
