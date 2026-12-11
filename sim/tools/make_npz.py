# a stack run in the simulator as gz_show's flight.npz: the TRUE pose (rec_truth.py) from COURSE - 2 s
# to the end of COURSE + 2 s, the se3 table as the dotted path, the map's gates
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from simroot import root; HOME = root(); REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json, sys
import numpy as np
import pandas as pd
truth_csv, run, table, out, title = sys.argv[1:6]
yaw_mode = sys.argv[6] if len(sys.argv) > 6 else "the table's heading"
d = pd.read_csv(truth_csv); tr = d[d.src == "truth"].sort_values("t").drop_duplicates("t")
cmd = pd.read_csv(run + "/csv/cmd.csv"); c = cmd[cmd.phase == "COURSE"].t_mono_s
tr = tr[(tr.t >= c.iloc[0] - 2.0) & (tr.t <= c.iloc[-1] + 2.0)]
t = tr.t.to_numpy() - tr.t.iloc[0]
r, p, y = (tr[k].to_numpy() for k in ("roll", "pitch", "yaw"))
cr, sr, cp, sp, cy, sy = np.cos(r / 2), np.sin(r / 2), np.cos(p / 2), np.sin(p / 2), np.cos(y / 2), np.sin(y / 2)
q = np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], 1)
X = np.hstack([tr[["pn", "pe", "pd"]].to_numpy(), tr[["vn", "ve", "vd"]].to_numpy(), q])
T = np.loadtxt(table, delimiter=",", skiprows=1)
m = json.load(open(REPO + "/flight_client/course_map_pq1.json"))["gates"][:11]
labels = ["1", "2", "3", "4", "5", "6", "7", "8", "9t", "9b", "10"]
# the run's own camera (its bundle): gz_show draws the FPV picture with it, at the run's tilt
b = json.load(open(run + "/bundle.json"))
K = b["vision"]["detector"]["detect"]["K"]
w = int(b["vision"]["tap_width"]); h = int(round(w * b["vision"]["camera"]["height"] / b["vision"]["camera"]["width"]))
# the tracking error: the true position less the reference se3 tracked (course.csv x_d), on the truth's clock
cr_ = pd.read_csv(run + "/csv/course.csv")
xd = np.stack([np.interp(tr.t, cr_.t_mono_s, cr_[k]) for k in ("x_d_n", "x_d_e", "x_d_d")], 1)
inc = (tr.t.to_numpy() >= c.iloc[0]) & (tr.t.to_numpy() <= c.iloc[-1])
err = np.where(inc, np.linalg.norm(tr[["pn", "pe", "pd"]].to_numpy() - xd, axis=1), np.nan)
# the estimate on the truth's clock, and every sighting the fusion was offered (mapgate.csv): gz_show draws the
# estimate on the overview and each fix where the detector put it, in the drone camera's picture
es = d[d.src == "est"].sort_values("t").drop_duplicates("t")
est = np.stack([np.interp(tr.t, es.t, es[k]) for k in ("pn", "pe", "pd")], 1)
mg = pd.read_csv(run + "/csv/mapgate.csv")
mg = mg[(mg.t_cap >= tr.t.iloc[0]) & (mg.t_cap <= tr.t.iloc[-1]) & np.isfinite(mg.az_deg) & np.isfinite(mg.range_m)]
fix = np.c_[mg.t_cap - tr.t.iloc[0], mg.accepted, mg.bearing, mg.range_m, np.radians(mg.az_deg), np.radians(mg.el_deg),
            mg.nx.fillna(0), mg.ny.fillna(0), mg.nz.fillna(0)].astype(float)
np.savez_compressed(out, t=t, x=X, yaw_ref=y, yaw_mode=yaw_mode, track_err=err, est_p=est, fix=fix,
                    fix_method=np.array(mg.method.astype(str).tolist(), dtype=str),
                    fix_gate=np.array(mg.gate.fillna("").astype(str).tolist(), dtype=str),
                    cam_K=np.array([K[0][0], K[1][1], K[0][2], K[1][2]]), cam_size=np.array([w, h]),
                    cam_offset=np.array(b["est"]["cam_offset"]), cam_tilt_deg=np.degrees(b["est"]["host"]["camera_tilt_rad"]),
                    cam_name="the run's (its bundle)",
                    path_pts=T[::10, 2:5], path_speed=np.linalg.norm(T[::10, 5:8], axis=1),
                    gate_p=np.array([g["opening_centre_ned"] for g in m]), gate_axis=np.array([g["through_axis_ned"] for g in m]),
                    gate_label=np.array(labels), arm=0.18, prop_d=0.2032, title=title)
print(f"{out}: {len(t)} poses over {t[-1]:.1f} s")
