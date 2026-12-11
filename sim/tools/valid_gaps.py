# the GAPS between VALID updates of ANY gate over a simulator run's course: a sighting the estimator ACCEPTED (mapgate.csv
# accepted 1) that is also CORRECT against the truth (fixes.py's ray: the camera at the plant's pose at t_cap plus the lever
# arm, to the matched opening's centre, body frame): its direction within --max-deg of the true ray and, for a ranged row,
# its range within --max-range-pct of the true range. The window runs from COURSE entry (course.csv's first row) to the
# LAST GATE PASS (the truth's last crossing inside an opening, gates.py's rule): what comes after the last gate does not
# count (Neel 2026-11-20). Prints the worst gap, the count over --gap-s (0.25), each such gap with the crossings it falls
# between, and the accepted rows that are NOT correct (wrong rows into the filter).
# --alias-stack: a GSC alias row (method ...+alias: GSC saw the 9t/9b stack but not which member; the fusion updates against the
# STACK MIXTURE and logs whichever member had the lower own NIS) is judged against BOTH stack members and is correct when it is
# correct for either; both counts are printed. --rows OUT.csv: every accepted row in the window with its verdict (and, for an alias
# row, its error against the other member).
#   valid_gaps.py RUN [--root DIR] [--bundle B.json] [--max-deg 5] [--max-range-pct 15] [--gap-s 0.25] [--json OUT] [--where-wrong]
#                 [--alias-stack] [--rows OUT.csv]
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root, course_map; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--bundle", default=None)
ap.add_argument("--max-deg", type=float, default=5.0)
ap.add_argument("--max-range-pct", type=float, default=15.0)
ap.add_argument("--gap-s", type=float, default=0.25)
ap.add_argument("--json", default=None)
ap.add_argument("--where-wrong", action="store_true", help="the wrong accepted rows by the passes they fall between")
ap.add_argument("--alias-stack", action="store_true", help="a GSC alias row is correct when it is correct for either stack member")
ap.add_argument("--rows", default=None, help="CSV of every accepted row in the window with its verdict")
a = ap.parse_args()
B = a.run
b = json.load(open(a.bundle or f"{HOME}/runs/{B}/bundle.json"))
lever = np.array(b["est"]["cam_offset"])
mp = json.load(open(course_map(HOME)))["gates"]
gates = {str(g["lap_gate"]): np.array(g["opening_centre_ned"]) for g in mp}
names = {0: "1", 1: "2", 2: "3", 3: "4", 4: "5", 5: "6", 6: "7", 7: "8", 8: "9t", 9: "9b", 10: "10"}

t = pd.read_csv(f"{HOME}/truth_{B}.csv")
t = t[t.src == "truth"].sort_values("t")
tt = t.t.to_numpy()
P, E = t[["pn", "pe", "pd"]].to_numpy(), np.unwrap(t[["roll", "pitch", "yaw"]].to_numpy(), axis=0)


def R(r, p, y):                       # FRD to NED, ZYX (fixes.py)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy],
                     [cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy],
                     [-sp, sr * cp, cr * cp]])


# the truth's crossings inside an opening (gates.py), absolute time
cross = []
for g in mp:
    if g["gate_id"] not in names:
        continue
    c, ax = np.array(g["opening_centre_ned"]), np.array(g["through_axis_ned"])
    lat = np.array([-ax[1], ax[0], 0.0]) / np.hypot(ax[0], ax[1])
    s = (P - c) @ ax
    for k in np.nonzero(np.sign(s[:-1]) != np.sign(s[1:]))[0]:
        u = s[k] / (s[k] - s[k + 1])
        p = P[k] + u * (P[k + 1] - P[k])
        y, z = (p - c) @ lat, -(p - c)[2]
        if max(abs(y), abs(z)) < 0.479 and s[k] < 0:
            cross.append((tt[k] + u * (tt[k + 1] - tt[k]), names[g["gate_id"]], 0.479 - max(abs(y), abs(z))))
cross.sort()
course = pd.read_csv(f"{HOME}/runs/{B}/csv/course.csv")
t0 = float(course.t_mono_s.iloc[0])
cross = [c for c in cross if c[0] >= t0]
if not cross:
    sys.exit(f"{B}: no gate passed after COURSE entry")
t1 = cross[-1][0]

m = pd.read_csv(f"{HOME}/runs/{B}/csv/mapgate.csv")
m = m[m.gate.astype(str).isin(gates) & np.isfinite(m.az_deg) & np.isfinite(m.el_deg) & (m.accepted == 1)].copy()
tc = m.t_cap.to_numpy()
pos = np.stack([np.interp(tc, tt, P[:, i]) for i in range(3)], 1)
eul = np.stack([np.interp(tc, tt, E[:, i]) for i in range(3)], 1)
az, el = np.radians(m.az_deg.to_numpy()), np.radians(m.el_deg.to_numpy())
u = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], 1)
ranged = (m.bearing.to_numpy() == 0) & np.isfinite(m.range_m.to_numpy())


def judge(gnames):
    """(angle error deg, range error %, true range m) of each row against the gate named in gnames"""
    v = np.empty((len(m), 3))
    for k, gname in enumerate(gnames):
        Rb = R(*eul[k])
        v[k] = Rb.T @ (gates[gname] - (pos[k] + Rb @ lever))
    rng = np.linalg.norm(v, axis=1)
    ang = np.degrees(np.arccos(np.clip(np.sum(u * v, 1) / rng, -1, 1)))
    return ang, np.where(ranged, np.abs(m.range_m.to_numpy() - rng) / rng * 100, 0.0), rng


gl = m.gate.astype(str).to_numpy()
ang, rerr, rng = judge(gl)
ok = (ang <= a.max_deg) & (rerr <= a.max_range_pct)
alias = m.method.astype(str).str.contains("+alias", regex=False).to_numpy() & np.isin(gl, ["9t", "9b"])
other = np.where(gl == "9t", "9b", np.where(gl == "9b", "9t", gl))
ang_o, rerr_o, rng_o = judge(other)
ok_o = alias & (ang_o <= a.max_deg) & (rerr_o <= a.max_range_pct)
ok_member = ok.copy()                     # the logged member only (the default verdict)
if a.alias_stack:
    ok = ok | ok_o
inwin = (tc >= t0) & (tc <= t1)
valid = np.unique(np.sort(tc[ok & inwin]))
edges = np.concatenate([[t0], valid, [t1]])
gaps = np.diff(edges)


def where(x0, x1):
    pr = [c[1] for c in cross if c[0] <= x0]
    nx = [c[1] for c in cross if c[0] >= x1]
    return f"{pr[-1] if pr else 'start'}>{nx[0] if nx else 'end'}"


big = [(float(edges[i] - t0), float(gaps[i]), where(edges[i], edges[i + 1])) for i in np.nonzero(gaps > a.gap_s)[0]]
wrong = m[inwin & ~ok]
k = int(np.argmax(gaps))
print(f"{B}: COURSE {t0:.2f} -> last gate pass {t1 - t0:.2f} s later ({len(cross)} passes, least margin "
      f"{min(c[2] for c in cross):+.2f} m at {min(cross, key=lambda c: c[2])[1]}); {int(inwin.sum())} accepted rows, "
      f"{len(valid)} valid ({a.max_deg:g} deg, {a.max_range_pct:g} %)")
print(f"  worst gap {gaps[k]:.3f} s at +{edges[k] - t0:.2f} s ({where(edges[k], edges[k + 1])}); {len(big)} gaps over {a.gap_s:g} s: "
      + " ".join(f"{g:.2f}@{w}" for _, g, w in big))
print(f"  accepted but not correct: {len(wrong)} rows ({len(wrong[(ang[inwin & ~ok] > 10)]) if len(wrong) else 0} over 10 deg)"
      + ("; by method: " + ", ".join(f"{q} {n}" for q, n in wrong.method.value_counts().items()) if len(wrong) else ""))
ia = inwin & alias
if ia.any():
    print(f"  alias rows (GSC stack, member unknown) accepted: {int(ia.sum())}; correct for the logged member {int((ok_member & ia).sum())}, "
          f"for the other member only {int((ok_o & ~ok_member & ia).sum())}, for neither {int((ia & ~ok_member & ~ok_o).sum())} "
          f"(verdict here: {'either member' if a.alias_stack else 'the logged member'}; --alias-stack judges against the stack)")
if a.rows:
    pd.DataFrame(dict(t_cap=tc, dt=tc - t0, gate=gl, method=m.method.astype(str).to_numpy(), accepted_ranged=ranged,
                      range_m=m.range_m.to_numpy(), true_range_m=rng, ang_deg=ang, rerr_pct=rerr, ok_member=ok_member, alias=alias,
                      ang_other_deg=np.where(alias, ang_o, np.nan), rerr_other_pct=np.where(alias, rerr_o, np.nan),
                      true_range_other_m=np.where(alias, rng_o, np.nan), ok_other=ok_o, ok=ok,
                      between=[where(x, x) for x in tc]))[inwin].to_csv(a.rows, index=False)
if a.where_wrong and len(wrong):
    w = wrong.assign(dt=wrong.t_cap - t0, ang=ang[inwin & ~ok], rerr=rerr[inwin & ~ok])
    w["between"] = [where(x, x) for x in w.t_cap]
    print("  where (between passes): " + ", ".join(f"{k} {len(g)} ({int((g.ang > 10).sum())} over 10 deg, {g.gate.astype(str).mode()[0]})"
                                                   for k, g in w.groupby("between", sort=False)))
if a.json:
    json.dump(dict(run=B, t0=t0, course_to_last_gate_s=t1 - t0, worst_gap_s=float(gaps[k]),
                   worst_at_s=float(edges[k] - t0), worst_where=where(edges[k], edges[k + 1]),
                   n_gaps_over=len(big), gaps_over=big, n_valid=int(len(valid)), n_accepted=int(inwin.sum()),
                   n_wrong=int(len(wrong)), n_wrong_10deg=int((ang[inwin & ~ok] > 10).sum()), alias_stack=a.alias_stack,
                   n_alias=int(ia.sum()), n_alias_ok_member=int((ok_member & ia).sum()),
                   n_alias_ok_other_only=int((ok_o & ~ok_member & ia).sum()), n_alias_ok_neither=int((ia & ~ok_member & ~ok_o).sum()),
                   passes=[dict(t=c[0] - t0, gate=c[1], margin_m=c[2]) for c in cross]),
              open(a.json, "w"), indent=1)
