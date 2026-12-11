#!/usr/bin/env python3
"""The course map being made, in the 3D simulator: the drone carried (or flown) round Gazebo's course, each sighting
drawn as a ray from it, and the gates of the map, as gate_slam solves them on the data so far, standing in the world as
glowing outlines that appear and settle onto Gazebo's own gates.

    python tools/slam/gz_slam_show.py prep SOURCE --out show.npz [--solves 24] [--jobs 6]          # numpy, scipy, pandas
    python3 -s tools/slam/gz_slam_show.py play show.npz --bundle BUNDLE --out DIR [--speed 3]       # Linux/WSL, ROS sourced

SOURCE
    synthetic[:PATTERN][@DEG]    a synthetic walk made here (synthetic_walk.py: PATTERN gates, open or middle; DEG its
                                 --max-off-axis), with the truth it was made from
    flight:RUN_DIR@TRUTH_CSV     a simulator flight: the run's folder (csv/, bundle.json) and sim/tools/rec_truth.py's
                                 csv of it (the scenario runner's truth_<run>.csv)

prep solves the map gate_slam.run's way on the sightings up to --solves moments (its t_window: the solve ./walk-course
runs, cut short), in parallel, and writes everything play needs into one .npz. Nothing in the solve reads the truth or
the course map: they are read after it, to place and to score.

WHERE THE MAP IS DRAWN. A solve's frame is its first keyframe's (the pad: north along the nose, heights above it). The
map is put into the world by the drone's TRUE pose at that keyframe, and by nothing else: no fit to the gates. So a gate
drawn off its Gazebo gate is the solve's error as it stands, drift included. One exception, said on the picture: a
flight whose FC reports no altitude (the simulator's Betaflight SITL has no barometer, so fc_altitude is 0 throughout)
has no height datum, and its map is raised by one constant, the median height error of its named gates.

play opens tools/quad/gz_show.py's world (the bundle's: the venue, its gates, the drone's camera) with the map's
outlines added, plays the true poses into it as gz_show does (set_pose_vector, real time x --speed) and records
DIR/gazebo_slam.mp4, 1920 x 1080: an orbiting camera on the whole course, the chase camera, the drone's own camera
(which does not see the outlines; a flight's detector fixes are drawn on it), and the map's scorecard. Stills in
DIR/stills/.
"""
import argparse
import math
import os
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
REF_MAP = os.path.join(REPO, "flight_client", "course_map_pq1.json")
NAMES = ["1", "2", "3", "4", "5", "6", "7", "8", "9t", "9b", "10"]
N_STRAY = 8                     # outlines kept for landmarks on no gate
NAME_WITHIN_M = 2.0             # a landmark this near a gate (3D, as drawn) is that gate's
FLAT_ALT_M = 0.05               # an FC altitude that never moves more than this is no altitude


# ================================================================================= prep (numpy, scipy, pandas)

def _rz(psi):
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _r_zyx(roll, pitch, yaw):
    """(n, 3, 3) body to NED, FRD body, Z-Y-X Euler angles."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.stack([np.stack([cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], -1),
                     np.stack([sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], -1),
                     np.stack([-sp, cp * sr, cp * cr], -1)], -2)


def _quat(r):
    """(n, 3, 3) rotation matrices to (n, 4) quaternions (w, x, y, z)."""
    out = np.zeros((len(r), 4))
    for i, m in enumerate(r):
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0:
            s = 2.0 * math.sqrt(tr + 1.0)
            out[i] = (0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s)
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
            out[i] = ((m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s)
        elif m[1, 1] > m[2, 2]:
            s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
            out[i] = ((m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s)
        else:
            s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
            out[i] = ((m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s)
    return out


def _reference():
    """The PQ1 openings Gazebo's world is built on (gazebo_world from the bundle's est.gates, which are the course
    map's): (names, centres, axes)."""
    import synthetic_walk as sw
    got = {name: (c, a) for name, c, a in sw.course()}
    return NAMES, np.array([got[n][0] for n in NAMES]), np.array([got[n][1] for n in NAMES])


def load_source(spec):
    """The source as a dict: fl, cfg, walk (bool), the truth (t, p, r_wb), title, sub, and a flight's extras."""
    import pandas as pd
    import gate_slam as gs
    kind, _, rest = spec.partition(":")
    if kind == "synthetic":
        import synthetic_walk as sw
        pattern, _, deg = (rest or "gates").partition("@")
        deg = float(deg) if deg else None
        d = tempfile.mkdtemp(prefix="aigp_gz_slam_")
        tr = sw.write_walk(d, pattern=pattern or "gates", max_off_axis_deg=deg)
        words = {"gates": "stopping before each gate and walking through it",
                 "open": "never through a gate: stops before and behind each, turning on the spot",
                 "middle": "only the middle of the course, turning on the spot"}[pattern or "gates"]
        cut = f", no sighting from over {deg:g} deg off a gate's axis" if deg is not None else ""
        return dict(fl=gs.load_walk(d), cfg=gs.walk_cfg(), walk=True, t=tr["t"], p=tr["p"], r=tr["r_wb"],       # the CSVs' clock
                    title="Mapping the course on foot, in Gazebo",
                    sub=f"A synthetic walk, {words}{cut}. Corners rendered through gollum's lens file; "
                        f"the pictures are Gazebo's at the same poses.",
                    alt_flat=False)
    if kind == "flight":
        run, _, truth = rest.partition("@")
        if not truth:
            raise SystemExit("gz_slam_show: flight:RUN_DIR@TRUTH_CSV")
        fl = gs.load_run_csv(os.path.join(run, "csv"))
        d = pd.read_csv(truth)
        tr = d[d.src == "truth"].sort_values("t").drop_duplicates("t")
        r = _r_zyx(tr.roll.to_numpy(), tr.pitch.to_numpy(), tr.yaw.to_numpy())
        alt = fl.alt if fl.alt is not None else np.zeros(1)
        out = dict(fl=fl, cfg=gs.Cfg(), walk=False, t=tr.t.to_numpy(), p=tr[["pn", "pe", "pd"]].to_numpy(), r=r,
                   title="Mapping the course in flight, in Gazebo",
                   sub=f"Run {os.path.basename(os.path.normpath(run))}, Gazebo with Betaflight SITL: the V3 detector on Gazebo's "
                       f"pictures and the FC's IMU. No course map goes into the solve.",
                   alt_flat=bool(np.ptp(alt) < FLAT_ALT_M))
        out.update(_flight_extras(run, tr, pd))
        return out
    raise SystemExit(f"gz_slam_show: {spec}: synthetic[:PATTERN][@DEG] | flight:RUN_DIR@TRUTH_CSV")


def _flight_extras(run, tr, pd):
    """What gz_show draws a flight's drone camera with (as sim/tools/make_npz.py): the run's camera and every fix
    the fusion was offered, on the truth's clock."""
    import json
    b = json.load(open(os.path.join(run, "bundle.json")))
    K = b["vision"]["detector"]["detect"]["K"]
    w = int(b["vision"]["tap_width"])
    h = int(round(w * b["vision"]["camera"]["height"] / b["vision"]["camera"]["width"]))
    mg = pd.read_csv(os.path.join(run, "csv", "mapgate.csv"))
    mg = mg[np.isfinite(mg.az_deg) & np.isfinite(mg.range_m)]
    t0 = float(tr.t.iloc[0])
    fix = np.c_[mg.t_cap - t0, mg.accepted, mg.bearing, mg.range_m, np.radians(mg.az_deg), np.radians(mg.el_deg),
                mg.nx.fillna(0), mg.ny.fillna(0), mg.nz.fillna(0)].astype(float)
    return dict(fix=fix, fix_method=np.array(mg.method.astype(str).tolist(), dtype=str),
                cam_K=np.array([K[0][0], K[1][1], K[0][2], K[1][2]]), cam_size=np.array([w, h]),
                cam_offset=np.array(b["est"]["cam_offset"]), cam_tilt_deg=np.degrees(b["est"]["host"]["camera_tilt_rad"]),
                cam_name="the run's (its bundle)")


def _solve_at(fl, cfg, T, final):
    """gate_slam.run on the sightings up to T, as plain arrays (the Problem itself stays in the worker)."""
    import gate_slam as gs
    t_start = time.time()
    try:
        p = gs.run(fl, cfg, t_window=(-np.inf, T))
    except gs.NothingToMap:
        return dict(T=T, G=0, secs=time.time() - t_start)
    cov, _ = p.covariance()
    pos, _, psi = p.poses
    out = dict(T=T, G=p.G, gates=np.asarray(p.gates, float), yaws=np.asarray(p.gate_yaws, float),
               sig=np.sqrt(np.maximum(cov[:, 0, 0], cov[:, 1, 1])), n=np.array([(p.label == g).sum() for g in range(p.G)]),
               t_kf0=float(p.t[0]), pos0=pos[0].copy(), psi0=float(psi[0]), secs=time.time() - t_start)
    if final:
        out.update(path_t=np.asarray(p.t, float), path_p=pos.copy(), s_t=p.s.t.to_numpy(float),
                   s_z=p.s[["zx", "zy", "zz"]].to_numpy(float), s_lab=np.asarray(p.label, int))
        try:
            sc = gs.score(p, REF_MAP)
            out["fit"] = dict(plan_rms_m=float(sc["rms_plan"]), landmarks=int(len(sc["table"])))
        except Exception as e:                      # scoring is for the caption only
            out["fit"] = dict(plan_rms_m=float("nan"), landmarks=0)
            print(f"gz_slam_show: the score failed: {e}", flush=True)
    return out


def _true_pose_at(src, t):
    """The truth's position and yaw at time t."""
    p = np.array([np.interp(t, src["t"], src["p"][:, i]) for i in range(3)])
    k = int(np.clip(np.searchsorted(src["t"], t), 0, len(src["t"]) - 1))
    r = src["r"][k]
    return p, math.atan2(r[1, 0], r[0, 0])


def _name(gates_w, ref_p):
    """Each drawn landmark's gate (its index in NAMES), or -1: nearest first, one landmark a gate, within NAME_WITHIN_M."""
    d = np.linalg.norm(gates_w[:, None, :] - ref_p[None, :, :], axis=2)
    out = -np.ones(len(gates_w), int)
    taken = set()
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > NAME_WITHIN_M:
            break
        if out[i] < 0 and j not in taken:
            out[i] = j
            taken.add(j)
    return out


def prep(a):
    from concurrent.futures import ProcessPoolExecutor
    import gate_slam as gs
    src = load_source(a.source)
    fl, cfg = src["fl"], src["cfg"]
    s = gs.usable(fl, cfg)
    ts0, ts1 = float(s.t.min()), float(s.t.max())
    Ts = [ts0 + (ts1 - ts0) * k / a.solves for k in range(1, a.solves + 1)]
    if not (src["t"][0] - 5.0 <= ts0 and ts1 <= src["t"][-1] + 5.0):
        raise SystemExit(f"gz_slam_show: the sightings ({ts0:.1f}-{ts1:.1f} s) are not on the truth's clock "
                         f"({src['t'][0]:.1f}-{src['t'][-1]:.1f} s)")
    print(f"gz_slam_show: {len(s)} usable sightings over {ts1 - ts0:.0f} s; {a.solves} solves on {a.jobs} processes", flush=True)
    c0 = time.time()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        futs = [ex.submit(_solve_at, fl, cfg, T, k == len(Ts) - 1) for k, T in enumerate(Ts)]
        steps = []
        for k, f in enumerate(futs):
            steps.append(f.result())
            print(f"  solve {k + 1}/{len(Ts)} to {Ts[k] - ts0:6.1f} s: {steps[-1]['G']} gates ({steps[-1]['secs']:.0f} s)", flush=True)
    print(f"gz_slam_show: solved in {time.time() - c0:.0f} s", flush=True)
    names, ref_p, ref_a = _reference()

    # each solve into the world by the true pose at its first keyframe: no fit
    def to_world(st, pts):
        p_true, yaw_true = _true_pose_at(src, st["t_kf0"])
        return (_rz(yaw_true - st["psi0"]) @ (np.asarray(pts, float) - st["pos0"]).T).T + p_true, yaw_true - st["psi0"]

    final = steps[-1]
    if final["G"] == 0:
        raise SystemExit("gz_slam_show: nothing to map")
    dz = 0.0
    if src["alt_flat"]:                              # no height datum: the median height error of the named gates
        gw, _ = to_world(final, final["gates"])
        lab = _name(np.c_[gw[:, :2], np.zeros(len(gw))], np.c_[ref_p[:, :2], np.zeros(len(ref_p))])
        ok = lab >= 0
        dz = float(np.median(ref_p[lab[ok], 2] - gw[ok, 2])) if ok.any() else 0.0
        print(f"gz_slam_show: the FC reports no altitude; the map is raised {-dz:+.2f} m (the median height error)")
    lm_p, lm_yaw, lm_sig, lm_n, lm_slot, off = [], [], [], [], [], [0]
    for st in steps:
        if st["G"]:
            gw, dyaw = to_world(st, st["gates"])
            gw[:, 2] += dz
            lab = _name(gw, ref_p)
            stray = iter(range(len(NAMES), len(NAMES) + N_STRAY))
            slot = np.array([j if j >= 0 else next(stray, -1) for j in lab])
            lm_p.append(gw)
            lm_yaw.append(st["yaws"] + dyaw)
            lm_sig.append(st["sig"])
            lm_n.append(st["n"])
            lm_slot.append(slot)
        off.append(off[-1] + st["G"])
    cat = (lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape))
    lm_p, lm_yaw, lm_sig = cat(lm_p, (0, 3)), cat(lm_yaw, (0,)), cat(lm_sig, (0,))
    lm_n, lm_slot = cat(lm_n, (0,)).astype(int), cat(lm_slot, (0,)).astype(int)

    # the final solve's sightings, each against the slot its landmark is drawn in
    f_slot = lm_slot[off[-2]:off[-1]]
    ray_slot = np.where(final["s_lab"] >= 0, f_slot[np.clip(final["s_lab"], 0, None)], -1)
    path_w, _ = to_world(final, final["path_p"])
    path_w[:, 2] += dz

    # the played span, from the truth: the walk's whole record, or a flight's from 3 s before its first sighting
    t_all = src["t"]
    lo = t_all[0] if src["walk"] else max(t_all[0], ts0 - 3.0)
    keep = (t_all >= lo) & (t_all <= t_all[-1])
    step = max(1, int(round(0.02 / float(np.median(np.diff(t_all))))))       # 50 a second at most
    idx = np.flatnonzero(keep)[::step]
    t0 = float(t_all[idx[0]])
    p, r = src["p"][idx], src["r"][idx]
    v = np.gradient(p, t_all[idx], axis=0)
    X = np.hstack([p, v, _quat(r)])
    out = dict(t=t_all[idx] - t0, x=X, yaw_ref=np.arctan2(r[:, 1, 0], r[:, 0, 0]), kind="walk" if src["walk"] else "flight",
               title=src["title"], sub=src["sub"], gate_p=ref_p, gate_axis=ref_a, gate_label=np.array(names),
               arm=0.18, prop_d=0.2032, dz=dz, n_solves=len(steps), solve_every=(ts1 - ts0) / len(steps),
               step_T=np.array([st["T"] for st in steps]) - t0, step_off=np.array(off),
               lm_p=lm_p, lm_yaw=lm_yaw, lm_sig=lm_sig, lm_n=lm_n, lm_slot=lm_slot,
               path_t=final["path_t"] - t0, path_p=path_w, ray_t=final["s_t"] - t0, ray_z=final["s_z"], ray_slot=ray_slot,
               fit_plan_rms=final["fit"]["plan_rms_m"])
    for k in ("fix", "fix_method", "cam_K", "cam_size", "cam_offset", "cam_tilt_deg", "cam_name"):
        if k in src:
            out[k] = src[k]
    if "fix" in out:
        out["fix"] = out["fix"].copy()
        out["fix"][:, 0] -= t0 - float(src["t"][0])
    np.savez_compressed(a.out, **out)
    fin = lm_slot[off[-2]:off[-1]]
    named = int((fin < len(NAMES)).sum())
    err = [np.linalg.norm(lm_p[off[-2] + i, :2] - ref_p[fin[i], :2]) for i in range(len(fin)) if fin[i] < len(NAMES)]
    print(f"gz_slam_show: {a.out}: {len(idx)} poses over {out['t'][-1]:.0f} s; the final map {final['G']} landmarks, "
          f"{named} on gates, plan error as drawn rms {math.sqrt(np.mean(np.square(err))) if err else float('nan'):.3f} m "
          f"(fitted as gate_slam scores: {final['fit']['plan_rms_m']:.3f} m)")
    return 0


# ================================================================================= play (Gazebo, the gz bindings)

GHOST_RGB = (0.10, 0.95, 1.00)            # a gate of the map
STRAY_RGB = (1.00, 0.20, 0.80)            # a landmark on no gate
HALF = 0.78                               # m, the outline's half size: on the 1.5 m opening's edge
SETTLE_S = 0.8                            # s of video an outline takes to move to its new solve
PICTURE_LAG_S = 0.08                      # wall s from a pose sent to its picture arriving (render, read back, transport)


def _glow(name, xyz, geometry, rgb, flags):
    r, g, b = rgb
    return (f'        <visual name="{name}"><pose>{xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f} 0 0 0</pose><geometry>{geometry}</geometry>'
            f"<cast_shadows>false</cast_shadows><material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>"
            f"<emissive>{r} {g} {b} 1</emissive></material><visibility_flags>{flags}</visibility_flags></visual>")


def ghost_sdf(gz_show, name, rgb):
    """One of the map's gates: the opening's outline, its centre and a stub along its axis (the model's x)."""
    box = "<box><size>{:.3f} {:.3f} {:.3f}</size></box>".format
    t = 0.07
    body = [_glow("top", (0, 0, HALF), box(t, 2 * HALF + t, t), rgb, gz_show.SHOW_FLAG),
            _glow("bottom", (0, 0, -HALF), box(t, 2 * HALF + t, t), rgb, gz_show.SHOW_FLAG),
            _glow("left", (0, HALF, 0), box(t, t, 2 * HALF + t), rgb, gz_show.SHOW_FLAG),
            _glow("right", (0, -HALF, 0), box(t, t, 2 * HALF + t), rgb, gz_show.SHOW_FLAG),
            _glow("axis", (0, 0, 0), box(1.0, 0.035, 0.035), rgb, gz_show.SHOW_FLAG),
            _glow("centre", (0, 0, 0), "<sphere><radius>0.08</radius></sphere>", rgb, gz_show.SHOW_FLAG)]
    return gz_show._free_model(name, body, pose="0 0 -40 0 0 0")


class GzCam:
    """Where a world point falls in one of the show's pictures: a Gazebo camera (x forward, y left, z up) at pos with
    orientation q (w, x, y, z), square pixels, horizontal field of view hfov."""

    def __init__(self, size, hfov):
        self.w, self.h = size
        self.f = (self.w / 2) / math.tan(hfov / 2)
        self.pos, self.R = np.zeros(3), np.eye(3)

    def set(self, pos, q):
        w, x, y, z = q
        self.pos = np.asarray(pos, float)
        self.R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                           [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                           [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    def px(self, p_ned, scale=1.0):
        """(n, 2) pixels and (n,) in-front flags for NED points."""
        p = np.atleast_2d(np.asarray(p_ned, float))
        g = np.c_[p[:, 0], -p[:, 1], -p[:, 2]] - self.pos
        d = g @ self.R
        front = d[:, 0] > 0.2
        x = np.where(front, d[:, 0], 1.0)
        return np.c_[self.w / 2 - self.f * d[:, 1] / x, self.h / 2 - self.f * d[:, 2] / x] * scale, front


class Show:
    """The map at a playback time: which outlines stand where (moving to each new solve over SETTLE_S of video), the
    per-gate rows, the rays of the last moments."""

    def __init__(self, F, speed):
        self.F = F
        self.T = F["step_T"]
        self.off = F["step_off"]
        self.n_slot = len(NAMES) + N_STRAY
        self.settle = SETTLE_S * speed
        self.ref = F["gate_p"]

    def step(self, t):
        return int(np.searchsorted(self.T, t, side="right")) - 1

    def slots(self, k):
        """{slot: (p, yaw, sig, n)} of solve k (-1: none yet)."""
        if k < 0:
            return {}
        a, b = self.off[k], self.off[k + 1]
        F = self.F
        return {int(F["lm_slot"][i]): (F["lm_p"][i], float(F["lm_yaw"][i]), float(F["lm_sig"][i]), int(F["lm_n"][i]))
                for i in range(a, b) if F["lm_slot"][i] >= 0}

    def at(self, t):
        """{slot: (p, yaw)} as drawn at t, the solve's index, and its slots."""
        k = self.step(t)
        now = self.slots(k)
        u = (t - self.T[k]) / self.settle if k >= 0 else 1.0
        if k <= 0 or u >= 1.0:
            return {s: (v[0], v[1]) for s, v in now.items()}, k, now
        before = self.slots(k - 1)
        e = 0.5 - 0.5 * math.cos(math.pi * u)
        out = {}
        for s, v in now.items():
            if s in before and s < len(NAMES):
                p0, y0 = before[s][0], before[s][1]
                dy = (v[1] - y0 + math.pi) % (2 * math.pi) - math.pi
                out[s] = (p0 + e * (v[0] - p0), y0 + e * dy)
            else:
                out[s] = (v[0], v[1])
        return out, k, now


def play(a):
    F = dict(np.load(a.show, allow_pickle=False))
    for k in ("kind", "title", "sub", "cam_name"):
        if k in F:
            F[k] = str(F[k])
    walk = F["kind"] == "walk"
    out = a.out
    os.makedirs(os.path.join(out, "stills"), exist_ok=True)
    for n in os.listdir(os.path.join(out, "stills")):
        if n.endswith(".png"):
            os.remove(os.path.join(out, "stills", n))
    sys.path.insert(0, os.path.join(REPO, "tools", "quad"))
    import cv2
    import gz_show

    half = (960, 540)
    orbit_size, orbit_hfov = half, 1.2
    sdf, cam_tilt = gz_show.make_world(a.bundle, F, half, None, False, None, a.look)
    extra = []
    for s in range(len(NAMES) + N_STRAY):
        extra += ghost_sdf(gz_show, f"ghost_{s:02d}", GHOST_RGB if s < len(NAMES) else STRAY_RGB)
    extra += gz_show._free_model("orbit", [gz_show._camera("orbit_cam", "/slam/orbit", orbit_size, orbit_hfov)])
    k = sdf.rindex("  </world>")
    sdf = sdf[:k] + "\n".join(extra) + "\n" + sdf[k:]
    world = os.path.join(out, "slam_course.sdf")
    with open(world, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(sdf)

    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.pose_pb2 import Pose
    from gz.msgs10.pose_v_pb2 import Pose_V
    from gz.transport13 import Node

    if os.path.join(REPO, "tools", "ros2") not in sys.path:
        sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))
    import gz_child                  # Mesa's adapter (gpu) is the one setting the gz child takes from a variable
    cmd = ["gz", "sim", "-r", world] if a.gui else ["gz", "sim", "-s", "-r", "--headless-rendering", world]
    gz = gz_child.popen(cmd, gpu=a.gpu, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    node = Node()

    t, X = F["t"], F["x"]
    show = Show(F, a.speed)
    ref_p, ref_names = F["gate_p"], [str(x) for x in F["gate_label"]]
    lo, hi = ref_p.min(axis=0), ref_p.max(axis=0)
    centre = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, -1.5])
    radius = 0.5 * float(np.hypot(hi[0] - lo[0], hi[1] - lo[1])) + 9.0
    height = 0.55 * radius
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(X[:, 0:3], axis=0), axis=1))])
    back_m, up_m = (2.6, 0.9) if walk else (1.8, 0.5)
    hold_s = a.hold
    T_orbit = a.orbit_s or max(60.0, t[-1] / a.speed * 1.0) * a.speed     # playback s a turn: once over the walk
    state = dict(t=0.0, k=0, theta=0.0, chase=(np.zeros(3), (1, 0, 0, 0)), orbit=(np.zeros(3), (1, 0, 0, 0)))
    cam_chase, cam_orbit = GzCam(half, 1.15), GzCam(orbit_size, orbit_hfov)

    def pose(name, xyz, q):
        m = Pose()
        m.name = name
        m.position.x, m.position.y, m.position.z = xyz
        m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = q
        return m

    def poses_at(tf, k, theta):
        p, q = X[k, 0:3], X[k, 6:10]
        xyz, qg = gz_show._gz(p), (q[0], q[1], -q[2], -q[3])
        bk = np.interp(arc[k] - back_m, arc, np.arange(len(arc)))
        kb = int(bk)
        pb = X[kb, 0:3] + (bk - kb) * (X[min(kb + 1, len(X) - 1), 0:3] - X[kb, 0:3])
        if arc[k] < back_m:
            y0 = float(F["yaw_ref"][0])
            pb = X[0, 0:3] - (back_m - arc[k]) * np.array([math.cos(y0), math.sin(y0), 0.0])
        cam = gz_show._gz(pb + np.array([0.0, 0.0, -up_m]))
        q_chase = gz_show.look_at(cam, xyz)
        ob = centre + np.array([radius * math.cos(theta), radius * math.sin(theta), -height])
        ocam, otgt = gz_show._gz(ob), gz_show._gz(centre)
        q_orbit = gz_show.look_at(ocam, otgt)
        now = time.time()
        for name, pq in (("chase", (np.array(cam), q_chase)), ("orbit", (np.array(ocam), q_orbit))):
            hist[name].append((now, pq))
            while len(hist[name]) > 2 and hist[name][1][0] < now - 2.0:
                hist[name].pop(0)
        out = [pose("drone", xyz, qg), pose("quad8", xyz, qg), pose("chase", cam, q_chase), pose("orbit", ocam, q_orbit)]
        drawn, _, _ = show.at(tf)
        for s in range(show.n_slot):
            if s in drawn:
                gp, gy = drawn[s]
                out.append(pose(f"ghost_{s:02d}", gz_show._gz(gp), (math.cos(-gy / 2), 0.0, 0.0, math.sin(-gy / 2))))
            else:
                out.append(pose(f"ghost_{s:02d}", (0.0, 0.0, -40.0), (1.0, 0.0, 0.0, 0.0)))
        return out

    svc_v = f"/world/{gz_show.WORLD}/set_pose_vector"
    timeout_ms = [300]

    def put(tf, k, theta):
        req = Pose_V()
        req.pose.extend(poses_at(tf, k, theta))
        ok, rep = node.request(svc_v, req, Pose_V, Boolean, timeout_ms[0])
        return bool(ok and rep.data)

    # ---- the picture
    latest, counts, lock = {}, {}, threading.Lock()
    hist = {"chase": [], "orbit": []}           # (wall time, (position, quaternion)) of each camera pose sent

    def sent_at(name, when):
        h = list(hist.get(name, ()))
        best = h[0][1] if h else (np.zeros(3), (1.0, 0.0, 0.0, 0.0))
        for t_sent, pq in h:
            if t_sent > when:
                break
            best = pq
        return best

    def on_image(name):
        def cb(msg):
            img = np.frombuffer(msg.data, np.uint8)
            if img.size != msg.height * msg.width * 3:
                return
            pq = sent_at(name, time.time() - PICTURE_LAG_S) if name in hist else None
            with lock:
                latest[name] = (img.reshape(msg.height, msg.width, 3)[:, :, ::-1], pq)
                counts[name] = counts.get(name, 0) + 1
        return cb

    draw_fix = gz_show.fix_drawer(F, cam_tilt, X, state) if "fix" in F and "cam_K" in F else None
    font = cv2.FONT_HERSHEY_SIMPLEX
    cyan, magenta, white, grey = (255, 242, 26), (204, 51, 255), (255, 255, 255), (150, 150, 150)

    def text(img, s, xy, scale=0.6, col=white, thick=1):
        cv2.putText(img, s, xy, font, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.putText(img, s, xy, font, scale, col, thick, cv2.LINE_AA)

    def rays_now(tf, k):
        """(origin, end, slot) of the sightings in the last 0.4 s of playback, in the world, from the true pose."""
        sel = np.flatnonzero((F["ray_t"] > tf - 0.4 * max(1.0, a.speed / 2)) & (F["ray_t"] <= tf))
        if not len(sel):
            return []
        kk = np.clip(np.searchsorted(t, F["ray_t"][sel]), 0, len(t) - 1)
        out = []
        for j, i in zip(sel, kk):
            w, x, y, z = X[i, 6:10]
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                          [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                          [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
            out.append((X[i, 0:3], X[i, 0:3] + R @ F["ray_z"][j], int(F["ray_slot"][j])))
        return out

    def overlay_3d(img, cam, pq, scale, tf, k, rays, trail):
        cam.set(*pq)
        if trail:
            pts, front = cam.px(X[:k + 1:4, 0:3], scale)
            if front.sum() > 1:
                cv2.polylines(img, [np.round(pts[front]).astype(np.int32)], False, (235, 235, 235), 1, cv2.LINE_AA)
        for o, e, s in rays:
            (p0, p1), f = cam.px(np.array([o, e]), scale)
            if f.all():
                col = cyan if 0 <= s < len(NAMES) else magenta
                cv2.line(img, tuple(int(round(c)) for c in p0), tuple(int(round(c)) for c in p1), col, 1, cv2.LINE_AA)
        drawn, _, _ = show.at(tf)
        for s, (gp, _) in drawn.items():
            (uv,), (f,) = cam.px(gp + np.array([0.0, 0.0, -HALF - 0.35]), scale)
            if f and 0 <= uv[0] < img.shape[1] and 0 <= uv[1] < img.shape[0]:
                label = ref_names[s] if s < len(NAMES) else "?"
                text(img, label, (int(uv[0]) - 8, int(uv[1])), 0.55, cyan if s < len(NAMES) else magenta, 1)

    def panel(frame, tf, k):
        x0, y0 = 980, 560
        drawn, step_k, now = show.at(tf)
        import textwrap
        text(frame, F["title"], (x0, y0 + 26), 0.62, white, 2)
        y = y0 + 32
        for line in textwrap.wrap(F["sub"], 92)[:3]:
            y += 20
            text(frame, line, (x0, y), 0.47, grey)
        y0 = y - 54                                  # the rest below the caption
        n_named = sum(1 for s in now if s < len(NAMES))
        n_stray = sum(1 for s in now if s >= len(NAMES))
        solves = f"map re-solved {step_k + 1} of {int(F['n_solves'])} times (every {float(F['solve_every']):.0f} s)" if step_k >= 0 \
            else "no map yet: the first solve waits for the first sightings"
        text(frame, f"t {tf:6.1f} s    {solves}", (x0, y0 + 106), 0.56)
        text(frame, f"landmarks {len(now)}: {n_named} on Gazebo's gates" + (f", {n_stray} on none" if n_stray else ""),
             (x0, y0 + 132), 0.56, cyan if not n_stray else white)
        hdr = ["gate", "sightings", "plan error", "height error", "1 sigma"]
        cols = [x0, x0 + 80, x0 + 210, x0 + 350, x0 + 510]
        yh = y0 + 166
        for c, h in zip(cols, hdr):
            text(frame, h, (c, yh), 0.5, grey)
        errs = []
        for i, name in enumerate(ref_names):
            y = yh + 24 * (i + 1)
            if i in now:
                gp, _, sig, n = now[i]
                e_plan = float(np.linalg.norm(gp[:2] - ref_p[i, :2]))
                e_h = float(-(gp[2] - ref_p[i, 2]))
                errs.append(e_plan)
                row = [name, f"{n}", f"{100 * e_plan:5.0f} cm", f"{100 * e_h:+5.0f} cm", f"{100 * sig:4.0f} cm"]
                col = cyan
            else:
                row, col = [name, "-", "not yet", "", ""], grey
            for c, v in zip(cols, row):
                text(frame, v, (c, y), 0.5, col)
        y = yh + 24 * 12 + 6
        if errs:
            text(frame, f"plan error rms {100 * math.sqrt(np.mean(np.square(errs))):.0f} cm over {len(errs)} gates: "
                        "placed by the true start pose, no fit", (x0, y), 0.5)
        if abs(float(F["dz"])) > 1e-6:
            text(frame, f"heights raised {-float(F['dz']):.2f} m: the simulated FC has no barometer, so no height datum",
                 (x0, y + 22), 0.47, (120, 200, 255))

    frame_lock = threading.Lock()
    rec = dict(writer=None, frames=0, last=None)
    for fourcc in ("avc1", "mp4v"):
        wr = cv2.VideoWriter(os.path.join(out, "gazebo_slam.mp4"), cv2.VideoWriter_fourcc(*fourcc), 30.0, (1920, 1080))
        if wr.isOpened():
            rec["writer"], rec["fourcc"] = wr, fourcc
            break
    if rec["writer"] is None:
        raise RuntimeError("cannot write gazebo_slam.mp4")

    def compose():
        with lock:
            got = dict(latest)
        tf, k = state["t"], state["k"]
        frame = np.full((1080, 1920, 3), 22, np.uint8)
        rays = rays_now(tf, k)
        if "orbit" in got:
            img = got["orbit"][0].copy()
            overlay_3d(img, cam_orbit, got["orbit"][1], 1.0, tf, k, rays, True)
            frame[:540, :960] = cv2.resize(img, (960, 540))
        if "chase" in got:
            img = got["chase"][0].copy()
            overlay_3d(img, cam_chase, got["chase"][1], 1.0, tf, k, rays, False)
            frame[:540, 960:] = cv2.resize(img, (960, 540))
        if "fpv" in got:
            img = got["fpv"][0].copy()
            if draw_fix is not None:
                draw_fix(img)
            frame[540:, :960] = cv2.resize(img, (960, 540))
        text(frame, "orbiting the course: cyan, the map's gates as solved; lines, the sightings", (10, 26), 0.56)
        text(frame, "chase camera", (970, 26), 0.56)
        text(frame, "the drone's camera (Gazebo's picture, without the outlines)"
             + ("; V3's fixes on it" if draw_fix is not None else ""), (10, 566), 0.56)
        panel(frame, tf, k)
        with frame_lock:
            rec["writer"].write(frame)
            rec["frames"] += 1
            rec["last"] = frame

    stop = threading.Event()

    def loop():
        t_next = time.time()
        while not stop.is_set():
            compose()
            t_next += a.slow / 30.0
            time.sleep(max(0.0, t_next - time.time()))

    def wait_until(cond, what):
        t_wait = time.time()
        while not cond():
            if gz.poll() is not None or time.time() - t_wait > 120:
                raise RuntimeError(f"gz_slam_show: {what} not after {time.time() - t_wait:.0f} s (gz exit {gz.poll()}, pictures {counts})")
            time.sleep(0.2)

    cams = [("orbit", "/slam/orbit"), ("chase", "/quad8/chase"), ("fpv", "/sim/camera/image_raw")]
    thread = None
    try:
        t_up = time.time()
        wait_until(lambda: put(0.0, 0, 0.0), "the server's set_pose_vector")
        for name, topic in cams:
            node.subscribe(Image, topic, on_image(name))
        wait_until(lambda: all(counts.get(c, 0) > 3 for c, _ in cams), "every camera's pictures")
        timeout_ms[0] = 5
        print(f"gz_slam_show: Gazebo up in {time.time() - t_up:.0f} s, recording with {rec['fourcc']}", flush=True)
        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        t0 = time.time() + 1.0
        next_still, end = 0.0, t[-1] + hold_s * a.speed
        while True:
            now = time.time()
            tf = max(0.0, (now - t0) * a.speed / a.slow)
            k = min(int(np.searchsorted(t, min(tf, t[-1]))), len(t) - 1)
            theta = 2 * math.pi * min(tf, t[-1]) / T_orbit + (0.0 if tf <= t[-1] else math.radians(60.0) * (tf - t[-1]) / (hold_s * a.speed))
            state["t"], state["k"] = min(tf, t[-1]), k
            put(tf, k, theta)
            if tf >= next_still:
                with frame_lock:
                    if rec["last"] is not None:
                        cv2.imwrite(os.path.join(out, "stills", f"t{tf:06.1f}.png"), rec["last"])
                next_still += a.stills_every
            if tf > end:
                break
            time.sleep(max(0.0, 1.0 / a.rate - (time.time() - now)))
        with frame_lock:
            if rec["last"] is not None:
                cv2.imwrite(os.path.join(out, "stills", "end.png"), rec["last"])
        wall = time.time() - t0
        print(f"gz_slam_show: {t[-1]:.0f} s played in {wall:.0f} s; pictures a second: "
              + ", ".join(f"{c} {counts.get(c, 0) / wall:.1f}" for c, _ in cams) + f"; {rec['frames']} video frames", flush=True)
    finally:
        stop.set()
        if thread is not None:
            thread.join(5.0)
        rec["writer"].release()
        if gz.poll() is None:
            gz.terminate()
            try:
                gz.wait(10)
            except subprocess.TimeoutExpired:
                gz.kill()
    print(f"gz_slam_show: {out}/gazebo_slam.mp4, {out}/stills/")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep", help="solve the map along the way and write the show's .npz")
    p.add_argument("source", help="synthetic[:PATTERN][@DEG] | flight:RUN_DIR@TRUTH_CSV")
    p.add_argument("--out", required=True, help="the .npz to write")
    p.add_argument("--solves", type=int, default=24, help="how many times the map is solved along the way (default 24)")
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="solves at once")
    q = sub.add_parser("play", help="play the .npz into Gazebo and record it")
    q.add_argument("show", help="prep's .npz")
    q.add_argument("--bundle", required=True, help="a bundle of the Gazebo profile: the world (a sim run's bundle.json, or tools/ros2/bundle.py's)")
    q.add_argument("--out", required=True, help="where gazebo_slam.mp4 and stills/ go")
    q.add_argument("--speed", type=float, default=3.0, help="playback speed (default 3)")
    q.add_argument("--hold", type=float, default=8.0, help="s of video at the end, the orbit going round the finished map")
    q.add_argument("--orbit-s", type=float, default=None, help="s of playback a turn of the orbit takes (default: one over the whole)")
    q.add_argument("--rate", type=float, default=60.0, help="Hz: poses sent to Gazebo")
    q.add_argument("--slow", type=float, default=1.0,
                   help="render this many times slower than the video plays (2: twice the pictures a second of video, "
                        "twice the time); the video's speed is unchanged")
    q.add_argument("--stills-every", type=float, default=10.0, help="s of playback between stills")
    q.add_argument("--look", default="venue", choices=["venue", "plain"])
    q.add_argument("--gpu", default="NVIDIA", help="WSL: render on the GPU whose name contains this")
    q.add_argument("--gui", action="store_true", help="Gazebo's window too")
    a = ap.parse_args(argv)
    return prep(a) if a.cmd == "prep" else play(a)


if __name__ == "__main__":
    sys.exit(main())
