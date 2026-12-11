#!/usr/bin/env python3
"""map_fusion on a synthetic course: the 11 openings of the PQ1 map, sightings made
from a true pose with the audit's noise, an ESKF15 held still. Plain script, no
pytest.

    py flight_client/test_map_fusion.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import params                                             # noqa: E402
if params.get("AIGP_DRONE", live=True) is None:           # no default drone: the one calibration in this repository
    params.override({"AIGP_DRONE": "gollum"}, "test: test_map_fusion")
import camera_model                                       # noqa: E402
import eskf15                                             # noqa: E402
import map_fusion as mf                                   # noqa: E402
from aigp.rotations import euler_to_quat                             # noqa: E402

fails = []


def chk(cond, label, extra=""):
    print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
    if not cond:
        fails.append(label)


GATES = mf.load_map()
BY = {g["label"]: g for g in GATES}
RNG = np.random.default_rng(3)
OFF = np.asarray(camera_model.CAM_OFFSET_BODY, float)     # the camera's lever arm from the CG (body frame, m)


def see(labels, p_true, yaw_true, t, sig_r=0.005, sig_t=0.01, bearing=(), det0=0, off=OFF):
    """Sightings of the named gates from the true pose (level) by a camera at
    `off` in the body frame, as gate_detector publishes them (the camera-relative
    fit plus the lever arm), PnP noise as the 2026-09-15 audit; `bearing` names
    get no normal, no corners, a 5x wrong range."""
    R = mf.rot_z(yaw_true)
    out = []
    for i, lab in enumerate(labels):
        g = BY[lab]
        rel = R.T @ (g["p"] - p_true) - off                # the gate from the camera
        r = float(np.linalg.norm(rel))
        u = rel / r
        e = RNG.normal(size=3) * sig_t * r
        e = e - u * float(e @ u) + u * RNG.normal() * sig_r * r
        n_w = g["axis"] * (1.0 if float((p_true - g["p"]) @ g["axis"]) > 0 else -1.0)
        if lab in bearing:
            out.append(mf.Sighting(t, off + u * 5.0 * r, None, range_trusted=False, area_px=20000.0, method="nf-pair",
                                   opening_center=True, det=det0 + i))
        else:
            out.append(mf.Sighting(t, off + rel + e, R.T @ n_w, reproj_px=0.8, area_px=2e6 / (r * r), method="solvepnp",
                                   det=det0 + i))
    return out


def filt(p, yaw, sigma_p, yaw_deg=1.0):
    e = eskf15.ESKF15(spawn_yaw=yaw)
    e.seed_from_rest(np.array([0.0, 0.0, -9.80665]), yaw=yaw)
    e.p = np.asarray(p, float).copy()
    e.q = euler_to_quat(0.0, 0.0, yaw)
    e.P[eskf15.IP, eskf15.IP] = np.eye(3) * sigma_p ** 2
    e.P[eskf15.ITH, eskf15.ITH] = np.diag([math.radians(0.5), math.radians(0.5), math.radians(yaw_deg)]) ** 2
    return e


def fusion(**kw):
    kw.setdefault("noise", mf.Noise())
    return mf.MapFusion(GATES, **kw)


# ---- 1. association: three gates in view, all matched to the right label ----------
p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0            # 5 m behind gate 1, facing north
e = filt(p_true + [0.3, -0.2, 0.05], yaw, sigma_p=0.5)
f = fusion()
res = f.offer(see(["1", "2", "3"], p_true, yaw, 10.0), e, 10.0)
st = [(r["status"], r["gate"], r["accepted"]) for r in res.records]
chk(all(s == "matched" and a for s, _, a in st) and [g for _, g, _ in st] == ["1", "2", "3"],
    "association: three gates in view match their own labels and fuse", str(st))
for k in range(1, 6):
    f.offer(see(["1", "2", "3"], p_true, yaw, 10.0 + k / 30.0), e, 10.0 + k / 30.0)
chk(np.linalg.norm(e.p - p_true) < 0.15, "association: six frames later the fused position is on the truth",
    f"{np.linalg.norm(e.p - p_true):.3f} m")
chk(all(r["nis_joint"] == r["nis_joint"] for r in res.records), "association: the joint score is recorded")

# ---- 2. joint compatibility: singles ambiguous at sigma 8 m, the pair decides -----
e = filt(p_true + [3.0, -2.0, 0.0], yaw, sigma_p=8.0)
f = fusion(joint=False, lost_sigma_m=20.0)
res = f.offer(see(["1"], p_true, yaw, 20.0), e, 20.0)
chk(res.records[0]["status"] == "ambiguous", "joint: alone at sigma 8 m a N-S gate is ambiguous (lookalikes)",
    f"{res.records[0]['status']} nis {res.records[0]['nis']:.2f} next {res.records[0]['nis2']:.2f}")
e = filt(p_true + [3.0, -2.0, 0.0], yaw, sigma_p=8.0)
f = fusion(joint=True, lost_sigma_m=20.0)
res = f.offer(see(["1", "3"], p_true, yaw, 20.0), e, 20.0)
st = [(r["status"], r["gate"]) for r in res.records]
chk(st == [("matched", "1"), ("matched", "3")], "joint: with an E-W gate in the same frame the pair is unique", str(st))
chk(np.linalg.norm(e.p - p_true) < 0.6, "joint: the pair pulls an 3.6 m error onto the truth", f"{np.linalg.norm(e.p - p_true):.2f} m")
# a pair whose relative geometry matches no map pair: gate 1 plus a sighting 6 m beside gate 3
e = filt(p_true + [3.0, -2.0, 0.0], yaw, sigma_p=8.0)
f = fusion(joint=True, lost_sigma_m=20.0)
ss = see(["1", "3"], p_true, yaw, 21.0)
ss[1].pos_body = ss[1].pos_body + np.array([0.0, 6.0, 0.0])
res = f.offer(ss, e, 21.0)
st = [(r["status"], r["gate"]) for r in res.records]
chk(not (st[0][0] == "matched" and st[1][0] == "matched" and st[1][1] == "3"),
    "joint: a pair that fits no map pair is not fused as one", str(st))

# ---- 3. deweighting: a 30 Hz burst on one gate counts as about one fix per second ----
e = filt(p_true, yaw, sigma_p=0.5)
f = fusion(tau_c=1.0)
fs = []
for k in range(30):
    t = 30.0 + k / 30.0
    res = f.offer(see(["1"], p_true, yaw, t), e, t)
    fs.append(res.records[0]["deweight"])
chk(fs == [float(k) for k in range(1, 31)], "deweight: the k-th fix within tau_c carries k x V", str(fs[:5]) + "...")
chk(abs(sum(1.0 / x for x in fs) - 3.99) < 0.05, "deweight: thirty fixes in a second are worth sum 1/k = 4.0", f"{sum(1.0 / x for x in fs):.2f}")
res = f.offer(see(["1"], p_true, yaw, 32.2), e, 32.2)
chk(res.records[0]["deweight"] == 1.0, "deweight: after a gap longer than tau_c the factor is 1 again")
e0 = filt(p_true, yaw, sigma_p=0.5)
f0 = fusion(tau_c=0.0)
for k in range(30):
    f0.offer(see(["1"], p_true, yaw, 30.0 + k / 30.0), e0, 30.0 + k / 30.0)
chk(math.sqrt(e0.P[0, 0]) < math.sqrt(e.P[0, 0]) * 0.6, "deweight: without it the filter is far more confident after the burst",
    f"sigma_n {math.sqrt(e0.P[0, 0]):.3f} vs {math.sqrt(e.P[0, 0]):.3f} m")

# ---- 4. bearing-only: the direction moves the state across the ray, not along it ----
# from the pad the ray to gate 1 runs on through gate 2, so a bearing alone is honestly
# ambiguous there; 6 m in front of gate 3 (E-W) the ray meets one gate only
g3 = BY["3"]
yaw3 = math.atan2(g3["axis"][1], g3["axis"][0])
p3 = g3["p"] - 6.0 * g3["axis"] + np.array([0.0, 0.0, 0.0])
lat = np.array([-g3["axis"][1], g3["axis"][0], 0.0])
e = filt(p3 + 0.4 * lat, yaw3, sigma_p=0.5)                  # 0.4 m beside the truth, across the ray
p_before = e.p.copy()
f = fusion()
res = f.offer(see(["3"], p3, yaw3, 40.0, bearing=("3",)), e, 40.0)
r = res.records[0]
dp = e.p - p_before
chk(r["status"] == "bearing" and r["accepted"], "bearing: a corner-less blob is matched and fused as bearing-only",
    f"{r['status']} nis {r['nis']:.2f} next {r['nis2']:.2f}")
chk(abs(float(dp @ g3["axis"])) < 0.02 and float(dp @ lat) < -0.1,
    "bearing: the correction is across the ray (toward the truth), not along it",
    f"along {float(dp @ g3['axis']):+.3f} m, across {float(dp @ lat):+.3f} m")
# the lever arm: the fusion takes the drone's calibration by default, and a bearing
# ray starts at the camera. With the camera 1 m to the right of the CG (exaggerated:
# the real arm is 12 cm forward, where it hardly turns the ray) a filter sitting on
# the truth must see no innovation from a bearing on gate 3; a ray taken from the
# body origin instead would read the blob 1 m beside the gate and pull the state.
chk(np.allclose(f.cam_offset, OFF) and np.allclose(mf.MapFusion(GATES, cam_offset=[1.0, 2.0, 3.0]).cam_offset, [1.0, 2.0, 3.0]),
    "lever arm: MapFusion takes the calibration's camera offset by default, an explicit one when given", str(f.cam_offset))
big = np.array([0.0, 1.0, 0.0])
e = filt(p3, yaw3, sigma_p=0.5)
p_before = e.p.copy()
res = mf.MapFusion(GATES, cam_offset=big).offer(see(["3"], p3, yaw3, 41.0, bearing=("3",), off=big), e, 41.0)
r = res.records[0]
chk(r["status"] == "bearing" and r["accepted"] and r["nis"] < 0.05 and np.linalg.norm(e.p - p_before) < 0.02,
    "lever arm: a bearing ray starts at the camera (no innovation from a truth-placed filter, 1 m arm)",
    f"{r['status']} nis {r['nis']:.3f}, moved {np.linalg.norm(e.p - p_before):.3f} m")
e = filt(p3, yaw3, sigma_p=0.5)
p_before = e.p.copy()
res = mf.MapFusion(GATES, cam_offset=np.zeros(3)).offer(see(["3"], p3, yaw3, 41.0, bearing=("3",), off=big), e, 41.0)
chk(np.linalg.norm(e.p - p_before) > 0.1, "lever arm: ignoring a 1 m arm makes the same bearing pull the state",
    f"moved {np.linalg.norm(e.p - p_before):.3f} m")

# ---- 4b. a bearing on a gate this close to the estimate is not fused (near_field_m; the board's 2.0 since 2026-10-03) ----
# the bearing test's spot, 6 m in front of gate 3
g3i = GATES.index(g3)
d3 = fusion()._gate_m(p3, g3i)
chk(abs(d3 - 6.0) < 1e-9, "near-field: the distance is the estimate's to the matched opening's centre", f"{d3:.6f} m")
e = filt(p3 + 0.4 * lat, yaw3, sigma_p=0.5)                  # 0.4 m across the ray: a bearing pulls it
res = fusion(near_field_m=2.0).offer(see(["3"], p3, yaw3, 42.0, bearing=("3",)), e, 42.0)
chk(res.records[0]["status"] == "bearing" and res.records[0]["accepted"],
    "near-field: its gate 6 m away, past 2 m, a bearing is matched and fused", res.records[0]["status"])
e = filt(p3 + 0.4 * lat, yaw3, sigma_p=0.5)
p_before = e.p.copy()
f = fusion(near_field_m=7.0)                                  # the same 6 m, now inside the distance
res = f.offer(see(["3"], p3, yaw3, 42.5, bearing=("3",)), e, 42.5)
r = res.records[0]
chk(r["status"] == "near_field" and r["gate"] == "3" and not r["accepted"] and np.array_equal(e.p, p_before)
    and f.n_accepted == 0,
    "near-field: within the distance, matched to its gate and not fused (status near_field), the filter untouched",
    f"{r['status']} gate {r['gate']} accepted {r['accepted']}, moved {np.linalg.norm(e.p - p_before):.3f} m")
ss = see(["3"], p3, yaw3, 43.0, bearing=("3",))
ss[0].method = "hsv+centroid"                                # a corner-less blob: whatever made the bearing
res = f.offer(ss, e, 43.0)
chk(res.records[0]["status"] == "near_field", "near-field: a bearing of any method is held to it", res.records[0]["status"])
e = filt(p_true + [0.3, -0.2, 0.05], yaw, sigma_p=0.5)
res = fusion(near_field_m=50.0).offer(see(["1", "2", "3"], p_true, yaw, 44.0), e, 44.0)
chk(all(r["status"] == "matched" and r["accepted"] for r in res.records),
    "near-field: ranged fits are untouched by the setting", str([r["status"] for r in res.records]))
chk(fusion().near_field_m == 0.0 and fusion().offer(see(["3"], p3, yaw3, 45.0, bearing=("3",)), filt(p3, yaw3, 0.5), 45.0)
    .records[0]["status"] == "bearing",
    "near-field: the module's default (0) fuses them, as 0185 flew (the board passes --gate-map-near-field-m)")

# ---- 5. relocalisation from the hypothesis list ---------------------------------
def lost_filter():
    e = filt(p_true + [12.0, -9.0, 0.0], yaw, sigma_p=8.0, yaw_deg=3.0)      # 15 m off, sigma past the lost rule
    return e

e = lost_filter()
f = fusion(lost_sigma_m=6.0, reloc=mf.Reloc(prior_k=0.0))
n_hyp = []
for k in range(4):
    res = f.offer(see(["1"], p_true, yaw, 50.0 + k * 0.1), e, 50.0 + k * 0.1)
    n_hyp.append(res.records[0]["n_hyp"])
chk(res.lost and res.reloc is None and 2 <= n_hyp[-1] <= 7 and f.n_reloc == 0,
    "reloc: one N-S gate alone leaves several hypotheses alive and no snap", f"hypotheses {n_hyp}")
# the E-W gate supports the one hypothesis that gate 1 built at the truth; gate 1's
# lookalikes (single-gate, reborn every frame) and gate 3's own (gate 6) cannot
res = f.offer(see(["1", "3"], p_true, yaw, 50.5), e, 50.5)
chk(f.n_reloc == 1 and res.reloc is not None and res.reloc["gates"] == ["1", "3"] and np.linalg.norm(e.p - p_true) < 1.5,
    "reloc: an E-W gate within the window singles out the true hypothesis and snaps the pose",
    f"{np.linalg.norm(e.p - p_true):.2f} m from the truth, relocs {f.n_reloc}")
e = lost_filter()
f = fusion(lost_sigma_m=6.0, reloc=mf.Reloc(prior_k=0.0))
for k in range(12):
    res = f.offer(see(["1"], p_true, yaw, 60.0 + k * 0.1), e, 60.0 + k * 0.1)
chk(f.n_reloc == 0 and res.lost, "reloc: the same gate for twelve frames never snaps on its own", f"hypotheses {res.records[0]['n_hyp']}")

# ---- 6. de-rotation: the hypothesis position off the filter's yaw, not the normal's ----
# The failure this is for: a noisy single-gate normal is a lever arm on the implied
# POSITION, so hypotheses land metres apart, never accumulate support across frames
# (tol_m 1.5 m) and the two-gate snap never fires. Run 0045 took 31.7 s and a 498 m
# jump to recover. A lost filter's position is wrong; its attitude is not.
g1 = next(g for g in GATES if g["label"] == "1")
R_true = mf.rot_z(yaw) @ mf.rot_level(0.0, 0.0)
pos_body = R_true.T @ (g1["p"] - p_true)                 # where gate 1 really is, body frame
n_true = R_true.T @ (-g1["axis"])                        # its normal, pointing back at the camera
bad = mf.rot_z(math.radians(10.0)) @ n_true              # 10 deg of normal error, the 4-8 px band

p_norm, _ = mf.implied_pose(pos_body, bad, g1, 1, 0.0, 0.0)
p_filt, yaw_n = mf.implied_pose(pos_body, bad, g1, 1, 0.0, 0.0, yaw_filter=yaw)
e_norm, e_filt = np.linalg.norm(p_norm - p_true), np.linalg.norm(p_filt - p_true)
rng = float(np.linalg.norm(pos_body))
chk(e_filt < 0.01 and e_norm > 0.5 and e_filt < e_norm,
    "de-rotation: a 10 deg normal error throws the implied position, the filter's yaw does not",
    f"normal-built {e_norm:.2f} m from truth, filter-built {e_filt:.3f} m at {rng:.1f} m range; "
    f"the error is the lever arm r*tan(10 deg), so {15 * math.tan(math.radians(10.0)):.1f} m at 15 m "
    f"-- past the 1.5 m tol_m that carries a hypothesis between frames")
chk(abs(abs(mf.wrap(yaw_n - yaw)) - math.radians(10.0)) < 1e-6,
    "de-rotation: implied_pose still reports the normal's yaw, so the +-heading side test is untouched",
    f"{math.degrees(mf.wrap(yaw_n - yaw)):+.2f} deg")
chk(mf.Reloc().yaw_from_filter is False and mf.Reloc(yaw_from_filter=True).yaw_from_filter is True,
    "de-rotation: off by default, on when asked")

# ---- 7. per-fit noise: the along-ray sigma from the fit's own reprojection ------
# A 0.2 px fit and a 2 px fit of the same gate at the same range were weighted alike
# by the flat k_r * r. fit_sigma propagates dr/r = dpx/px instead, floored at k_r * r.
flat, fit = mf.Noise(fit_sigma=False), mf.Noise(fit_sigma=True)
def sr(noise, reproj, area=40000.0, rng=12.0):
    s = mf.Sighting(0.0, [rng, 0.0, 0.0], reproj_px=reproj, area_px=area)
    V = noise.V(s)
    u = np.array([1.0, 0.0, 0.0])
    return math.sqrt(float(u @ V @ u) - noise.map_sigma ** 2)   # the along-ray term

tight, loose = sr(fit, 0.2), sr(fit, 4.0)
chk(loose > 2.0 * tight, "per-fit noise: a 4 px fit is weighted far looser than a 0.2 px one",
    f"0.2 px -> {tight:.2f} m, 4 px -> {loose:.2f} m at 12 m")
# conservative by construction: never tighter than the flat model it replaces
chk(all(sr(fit, e) >= sr(flat, e) - 1e-9 for e in (0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0)),
    "per-fit noise: never tighter than the flat model, at any reprojection error")
# the detector's own sigma still wins when it gives one
s = mf.Sighting(0.0, [12.0, 0.0, 0.0], reproj_px=4.0, area_px=40000.0, range_sigma_m=0.35)
u = np.array([1.0, 0.0, 0.0])
chk(abs(math.sqrt(float(u @ fit.V(s) @ u) - fit.map_sigma ** 2) - 0.35) < 1e-6,
    "per-fit noise: the detector's own range_sigma_m still takes precedence")

# ---- camera pitch from the pad (METHOD 5.4): a camera tilted 4 deg further up than the
# file, the body on uneven noodles (roll 3, pitch -2 deg), the lens 0.103 m up in the box
roll, pitch, d_true, h_cam = math.radians(3.0), math.radians(-2.0), math.radians(4.0), 0.103
L = mf.rot_level(roll, pitch)
g1 = BY["1"]
cam_w = np.array([0.0, 0.0, -h_cam])
u_true = L.T @ (g1["p"] - cam_w)                           # the gate from the lens, body axes
c, sn = math.cos(-d_true), math.sin(-d_true)               # as published at the file's tilt
u_pub = np.array([c * u_true[0] + sn * u_true[2], u_true[1], -sn * u_true[0] + c * u_true[2]])
s = mf.Sighting(0.0, OFF + u_pub, normal_body=L.T @ -g1["axis"], area_px=5e4, reproj_px=0.3)
d = mf.pad_pitch(s, -g1["p"][2], h_cam, OFF, roll, pitch)
chk(d is not None and abs(math.degrees(d - d_true)) < 0.01, "pad pitch: a 4 deg mount error is recovered with roll",
    f"{math.degrees(d):.4f} deg" if d is not None else "no root")
mf.retilt_sighting(s, d, OFF)
chk(np.allclose(s.pos_body - OFF, u_true, atol=1e-6), "pad pitch: the retilted sighting is the true one")

# ---- timing (2026-09-19): what is decided and fused must not depend on how late a frame
# arrives. The same sightings of a drone flying north at 1.8 m/s, offered at capture and
# 250 ms after it (the board's latency), through the same filter.
import copy                                                # noqa: E402
F_REST = np.array([0.0, 0.0, -9.80665])                   # specific force, level and unaccelerated
p0, v0 = BY["1"]["p"] + np.array([-9.0, 0.3, 0.2]), np.array([1.8, 0.0, 0.0])
frames = [(k / 30.0, see(["1", "3"], p0 + v0 * (k / 30.0), 0.0, 100.0 + k / 30.0)) for k in range(3, 60)]    # after the first IMU sample
runs = []
for lat in (0.0, 0.25):
    e = filt(p0, 0.0, 0.3)
    e.v = v0.copy()
    fu = fusion()
    q = [(t + lat, copy.deepcopy(ss)) for t, ss in frames]
    recs = []
    for k in range(1, 500):
        t = k / 200.0
        e.predict(F_REST, np.zeros(3), 1.0 / 200.0, t_us=int((100.0 + t) * 1e6))
        while q and q[0][0] <= t:
            recs += fu.offer(q.pop(0)[1], e, 100.0 + t).records
    runs.append((e, recs))
(ea, ra), (eb, rb) = runs
dn = max(abs(x["nis"] - y["nis"]) for x, y in zip(ra, rb))
chk(len(ra) == len(rb) and [r["status"] for r in ra] == [r["status"] for r in rb],
    "timing: the same decisions at 0 and 250 ms latency", f"{sum(r['accepted'] for r in ra)} fixes")
chk(dn < 1e-6, "timing: the same association NIS at 0 and 250 ms latency", f"{dn:.1e}")
chk(np.allclose(ea.p, eb.p, atol=1e-6) and np.allclose(ea.P, eb.P, atol=1e-9),
    "timing: the same final state at 0 and 250 ms latency", f"{np.abs(ea.p - eb.p).max():.1e} m")

# a start pose from the gate is not undone by a frame captured before it (0092)
e = filt(np.zeros(3), 0.0, 1.0)
for k in range(1, 100):
    e.predict(F_REST, np.zeros(3), 0.005, t_us=int((200.0 + k * 0.005) * 1e6))
fu = fusion()
p_true = BY["1"]["p"] + np.array([-8.0, 0.4, 1.2])
info = fu.init_from_gate(see(["1"], p_true, 0.0, 200.45), e, "1", 0.0, 0.0)
p_init = e.p.copy()
for k in range(100, 140):
    e.predict(F_REST, np.zeros(3), 0.005, t_us=int((200.0 + k * 0.005) * 1e6))
res = fu.offer(see(["1"], p_true, 0.0, 200.40), e, 200.7)
chk(info is not None and res.records[0]["status"] == "stale" and np.allclose(e.p, p_init, atol=1e-6),
    "reset: a frame captured before the start pose is dropped, the pose kept", f"{np.abs(e.p - p_init).max():.1e} m")
res = fu.offer(see(["1"], p_true, 0.0, 200.6), e, 200.7)
chk(res.records[0]["accepted"], "reset: a frame captured after it is fused")

# ---- a BEARING-ONLY sighting never writes attitude, however good its normal looks --
# 100 % of accepted rows carried a finite normal on 0122/0123 and 390 of 0122's were
# status='bearing' v2+corners+mixed; the ESKF ran 1.5-4.3 deg off the FC in pitch in every
# one of the seven 2026-09-19 runs while roll stayed under 0.35 deg (H3).
p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
g1 = BY["1"]
n_w = g1["axis"] * (1.0 if float((p_true - g1["p"]) @ g1["axis"]) > 0 else -1.0)
rel = (g1["p"] - p_true) - OFF
for trusted, want in ((True, True), (False, False)):
    e = filt(p_true + [0.05, -0.03, 0.02], yaw, sigma_p=0.08)
    # normal_max_range_m 0 so the RANGE rule is not what decides this, and bearing_margin 0
    # so association is not: a lone ray up the course is a runner-up to gate 2 whatever the
    # attitude term does, and this check is about the attitude term.
    f = fusion(normal_max_range_m=0.0, bearing_margin=0.0)
    s = mf.Sighting(10.0, OFF + rel, n_w.copy(), reproj_px=0.8, area_px=2e5,
                    method="v2+pnp+outer" if trusted else "v2+corners+mixed",
                    range_trusted=trusted, opening_center=True, det=0)
    rec = f.offer([s], e, 10.0).records[0]
    got = rec["normal_ok"] is not None
    chk(rec["accepted"] and got is want,
        "attitude: a %s sighting %s write the gate normal"
        % ("ranged" if trusted else "bearing-only", "does" if want else "does NOT"),
        "accepted=%s normal_ok=%r" % (rec["accepted"], rec["normal_ok"]))

# ---- a FAR v2 gate gives range and bearing, never attitude -------------------------
# The `n_ranged >= 2` escape hatch is a fact about the frame, not the fit, and with the
# segmenter's strong restore ranging gates 2 and 3 from the pad it fired on 1774 pad frames
# instead of 261, offering 539 normals from 68-74 px gates at 68 deg. It no longer applies to
# a v2-origin sighting. A classical-origin one -- including the ones V1pV2 carries in
# v1's list -- keeps it, so the path that flies today is unchanged.
p_true, yaw = np.array([2.0, 0.0, -1.35]), 0.0
g1, g2 = BY["1"], BY["2"]
n1 = g1["axis"] * (1.0 if float((p_true - g1["p"]) @ g1["axis"]) > 0 else -1.0)
n2 = g2["axis"] * (1.0 if float((p_true - g2["p"]) @ g2["axis"]) > 0 else -1.0)
rel1, rel2 = (g1["p"] - p_true) - OFF, (g2["p"] - p_true) - OFF
for method, want in (("v2+pnp+outer", "yaw"), ("hsv+quad+outer", "normal")):
    e = filt(p_true + [0.05, -0.03, 0.02], yaw, sigma_p=0.08)
    # gate 1 is 5.4 m from this pose, so the window is set below that to put it PAST it
    f = fusion(normal_max_range_m=5.0, bearing_margin=0.0)
    ss = [mf.Sighting(10.0, OFF + rel1, n1.copy(), reproj_px=0.8, area_px=2e5, method=method,
                      range_trusted=True, opening_center=True, det=0),
          # gate 2 only makes n_ranged 2; no normal, so every attitude update below is gate 1's
          mf.Sighting(10.0, OFF + rel2, None, reproj_px=0.8, area_px=2e5, method=method,
                      range_trusted=True, opening_center=True, det=1)]
    rec = f.offer(ss, e, 10.0).records[0]
    names = [u.name for u in e.updates]
    chk(rec["accepted"] and want in names and (want == "normal" or "normal" not in names),
        "attitude: past the window a %s sighting gives %s"
        % ("v2" if want == "yaw" else "classical",
           "heading only, even with two ranged gates" if want == "yaw" else "its full normal as today"),
        "updates=%s" % names[-4:])

# inside the window a v2 normal is still fused: the rule is about FAR gates only
e = filt(p_true + [0.05, -0.03, 0.02], yaw, sigma_p=0.08)
f = fusion(normal_max_range_m=20.0, bearing_margin=0.0)
rec = f.offer([mf.Sighting(10.0, OFF + rel1, n1.copy(), reproj_px=0.8, area_px=2e5,
                           method="v2+pnp+outer", range_trusted=True, opening_center=True,
                           det=0)], e, 10.0).records[0]
chk(rec["accepted"] and [u.name for u in e.updates][-1] == "normal",
    "attitude: inside the window a v2 normal is fused exactly as before")

# two fits of ONE gate in a frame (v2 double-publishes a gate on ~5 % of course frames, on 99 %
# of Frodo 0191_watch from 17 m): one is fused, the other is its `duplicate`, neither `ambiguous`
# (before 2026-09-21 the joint test marked both ambiguous and fused neither: 0160 lost 83
# frames' ranged fixes, 0191 all but 22)
e = filt(np.array([0.0, 0.0, -1.4]), 0.0, 0.3)
twin = see(["1"], np.array([0.0, 0.0, -1.4]), 0.0, 10.0) + see(["1"], np.array([0.0, 0.0, -1.4]), 0.0, 10.0, det0=5)
twin[1].reproj_px = 1.5                                   # the worse copy
res = fusion().offer(twin, e, 10.0)
st = sorted(r["status"] for r in res.records)
chk(st == ["duplicate", "matched"] and sum(r["accepted"] for r in res.records) == 1,
    "twins: two fits of one gate in a frame -> one matched and fused, one duplicate (was: both ambiguous, none fused)",
    f"statuses {st}, accepted {sum(r['accepted'] for r in res.records)}")
chk(next(r for r in res.records if r["status"] == "matched")["det"] == 0,
    "twins: the tighter fit is the one fused", [(r["det"], r["status"]) for r in res.records])

# ---- 5. the measured covariance (Noise.pose_cov, default off): a bad fix is weighed by its own sigma -------------------------
# A gate-3 fix 15 % long, as 9b's partial fits read: once with the covariance of a tight corner fit (3 cm along the ray), once
# with a partial fit's (1.5 m along it). Fixed model: the same weight either way. Measured model: the wide one barely moves
# the estimate and the tight one moves it as far as its covariance says.
def long_fix(cov_along, lab="3", frac=1.15, t=50.0):
    g = BY[lab]
    yw = math.atan2(g["axis"][1], g["axis"][0])
    p0 = g["p"] - 8.0 * g["axis"]
    s0 = see([lab], p0, yw, t, sig_r=0.0, sig_t=0.0)[0]
    ray = (s0.pos_body - OFF) / np.linalg.norm(s0.pos_body - OFF)
    s0.pos_body = OFF + (s0.pos_body - OFF) * frac                      # 15 % long along the ray
    s0.pos_cov_body = np.eye(3) * 0.02 ** 2 + np.outer(ray, ray) * (cov_along ** 2 - 0.02 ** 2)
    s0.normal_sigma = math.radians(1.0)
    return p0, yw, s0, ray


def moved_by(noise, cov_along, frac=1.15):
    p0, yw, s0, ray = long_fix(cov_along, frac=frac)
    e = filt(p0, yw, sigma_p=0.5)
    r = fusion(noise=noise, tau_c=0.0).offer([s0], e, 50.0).records[0]
    return float(np.linalg.norm(e.p - p0)), r


nz_on = mf.Noise(pose_cov=True, cov_floor_m=0.05, cov_map_sigma=0.1)
d_fix_t, _ = moved_by(mf.Noise(), 0.03)
d_fix_w, _ = moved_by(mf.Noise(), 1.5)
chk(abs(d_fix_t - d_fix_w) < 1e-9, "pose_cov off: a fix's covariance is ignored (tight and wide move the estimate alike)",
    f"tight {d_fix_t:.4f} m, wide {d_fix_w:.4f} m")
d_tight, r_t = moved_by(nz_on, 0.03)
d_wide, r_w = moved_by(nz_on, 1.5)
chk(r_t["accepted"] and r_w["accepted"] and d_wide < 0.35 * d_tight,
    "pose_cov on: the wide-covariance 15 %-long fix moves the estimate under a third as far as the tight one",
    f"tight {d_tight:.3f} m, wide {d_wide:.3f} m; fixed model moved {d_fix_t:.3f} m for both")
chk(d_wide < 0.6 * d_fix_w, "pose_cov on: the wide fix is trusted less than the fixed model trusted it",
    f"{d_wide:.3f} m against the fixed model's {d_fix_w:.3f} m")
# its V is exactly cov_scale x cov + (floor^2 + map^2) I, and a bearing-only sighting keeps the fixed model
p0, yw, s0, ray = long_fix(0.4)
want = 2.0 * s0.pos_cov_body + np.eye(3) * (0.07 ** 2 + 0.2 ** 2)
got = mf.Noise(pose_cov=True, cov_scale=2.0, cov_floor_m=0.07, cov_map_sigma=0.2).V(s0)
chk(np.array_equal(got, want), "pose_cov on: V = cov_scale x the fix's covariance + (floor^2 + map^2) I, exactly",
    f"max difference {float(np.max(np.abs(got - want))):.2e}")
# a bearing-only sighting with a measured covariance (pose_uncertainty.BearingNoise) takes it (588c33d); without one it keeps the fixed model
s_b = mf.Sighting(50.0, s0.pos_body, None, range_trusted=False, pos_cov_body=s0.pos_cov_body)
chk(np.array_equal(mf.Noise(pose_cov=True).V(s_b), mf.Noise(pose_cov=True).cov_scale * s0.pos_cov_body
                   + np.eye(3) * (mf.Noise().cov_floor_m ** 2 + mf.Noise().cov_map_sigma ** 2)),
    "pose_cov on: a bearing-only sighting with a measured covariance takes it")
s_b0 = mf.Sighting(50.0, s0.pos_body, None, range_trusted=False)
chk(np.array_equal(mf.Noise(pose_cov=True).V(s_b0), mf.Noise().V(s_b0)), "pose_cov on: a bearing-only sighting with no covariance keeps the fixed model")
s_n = mf.Sighting(50.0, s0.pos_body, s0.normal_body, range_trusted=True)
chk(np.array_equal(mf.Noise(pose_cov=True).V(s_n), mf.Noise().V(s_n)), "pose_cov on: a fix with no measured covariance keeps the fixed model")
chk(np.array_equal(mf.Noise().V(s0), mf.Noise(pose_cov=False, cov_scale=7.0, cov_floor_m=3.0).V(s0)),
    "pose_cov off: V ignores the covariance and every cov_* setting")
# the normal: the measured sigma, floored
chk(mf.Noise(pose_cov=True, cov_normal_floor_deg=0.5).normal_sigma_of(s0)[1] == max(math.radians(1.0), math.radians(0.5)) and
    mf.Noise(pose_cov=True).normal_sigma_of(s0)[1] == math.radians(3.0) and
    mf.Noise().normal_sigma_of(s0) == (math.sin(math.radians(5.0)), math.radians(5.0)),
    "normal sigma: the measured one when pose_cov is on (floored, 3 deg by default), the fixed 5 deg when off")
# the NIS gate runs on the measured V: the same 15 %-long fix is refused when its covariance says it is a 3 cm fix, and kept when
# it says 1.5 m (what the fixed model, blind to the difference, cannot do)
p0, yw, s0, ray = long_fix(0.03, frac=1.5)
e = filt(p0, yw, sigma_p=0.3)
r_hard = fusion(noise=nz_on, tau_c=0.0, assoc_conf=0.999).offer([s0], e, 50.0).records[0]
p0, yw, s1, ray = long_fix(1.5, frac=1.5)
e = filt(p0, yw, sigma_p=0.3)
r_soft = fusion(noise=nz_on, tau_c=0.0, assoc_conf=0.999).offer([s1], e, 50.0).records[0]
chk(r_hard["nis"] > 5.0 * r_soft["nis"] and r_hard["nis"] > 100.0 and r_soft["nis"] < 8.0,
    "NIS gate on the measured V: a 50 %-long fix scores far worse under a 3 cm covariance than under a 1.5 m one",
    f"NIS {r_hard['nis']:.1f} (3 cm) against {r_soft['nis']:.1f} (1.5 m)")

print("\n%d checks failed" % len(fails) if fails else "\nall checks passed")
sys.exit(1 if fails else 0)
