#!/usr/bin/env python3
"""Run the course-map solve (gate_slam.py) on any source and log everything it did, into one folder, for analysis.

    python tools/slam/slam_run.py SOURCE [--out DIR] [--reference MAP | none] [--steps N] [--truth CSV] [...]

    python tools/slam/slam_run.py synthetic                                  # the rehearsal walk (./walk-course demo)
    python tools/slam/slam_run.py synthetic:open@60 --steps 12                # round the gates, a 60 deg detector, the map over time
    python tools/slam/slam_run.py synthetic:full@60 --track oval --occlusion  # another course (tools/slam/tracks.py), scored against it
    python tools/slam/slam_run.py walk "$LOGS/quick/gollum/0190_walk"         # also walk:DIR
    python tools/slam/slam_run.py baseline:regression/baseline/gollum_0185    # flight 0185's own sightings
    python tools/slam/slam_run.py flight:RUN_DIR --truth truth_NNNN_auto.csv  # a simulator flight, scored against its truth

SOURCE
    synthetic[:PATTERN][@DEG]   a synthetic walk made into the folder (synthetic_walk.py --pattern, --max-off-axis), with its truth;
                                on PQ1's gates, or with --track on any course (scored against that course unless --reference says)
    walk:RUN_DIR                a hand-carried walk, its csv/ exported from flight.aigplog if missing
    flight:RUN_DIR              a flight's run folder or its csv/ (onboard/export_aigplog.py, tools/ros2/bag_to_csv.py)
    baseline:CASE_DIR           a regression/baseline/ case

The solve is gate_slam.run exactly as gate_slam.py and ./walk-course run it; nothing here changes a number. The folder
(default: local.yaml's `results:`/slam/NAME_STAMP, else ~/aigp_results/slam/NAME_STAMP) holds what went in, what each
stage did, the solution with every residual, the map, its score, plots and where it all came from. README.txt in it
lists every file and column. tools/scenario.py's `slam` kind runs this, so a scenario yaml logs the same.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "tools"))
import gate_slam as gs  # noqa: E402

DEFAULT_REF = "flight_client/course_map_pq1.json"
TRUTH_MATCH_M = 3.0    # m in 3D: a landmark further than this from every reference gate, once anchored, matches none


# ================================================================================================ helpers

class Log:
    """The console and solve.log: say() writes to both; the solver's own printout goes to the log only."""

    def __init__(self, path):
        self.fh = open(path, "w", encoding="utf-8")

    def say(self, *parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.fh.write(text + "\n")
        self.fh.flush()

    @contextlib.contextmanager
    def quiet(self):
        """The solver's prints (its iterations) into the log, not the console."""
        with contextlib.redirect_stdout(self.fh):
            yield
        self.fh.flush()


def jsonable(v):
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def write_json(path, obj):
    Path(path).write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8")


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def provenance(argv):
    vers = {}
    for mod in ("numpy", "scipy", "pandas", "cv2", "matplotlib"):
        try:
            vers[mod] = __import__(mod).__version__
        except Exception:                           # noqa: BLE001  (a missing package is reported, not fatal)
            vers[mod] = None
    status = git("status", "--porcelain")
    return dict(command=[sys.executable, *argv], started=time.strftime("%Y-%m-%d %H:%M:%S %z"), host=platform.node(),
                platform=platform.platform(), python=platform.python_version(), packages=vers,
                git=dict(commit=git("rev-parse", "HEAD"), branch=git("rev-parse", "--abbrev-ref", "HEAD"),
                         uncommitted_files=len(status.splitlines()) if status else 0))


# ================================================================================================ the source

def parse_source(spec, path=None):
    kind, _, rest = spec.partition(":")
    if path is not None:                       # `walk DIR`: the path its own argument (Git Bash converts it for a Windows Python)
        if rest or kind == "synthetic":
            raise SystemExit(f"slam_run: {spec!r} and {path!r}: a path once, and none for a synthetic walk")
        rest = path
    if kind == "synthetic":
        pattern, _, deg = (rest or "gates").partition("@")
        return dict(kind=kind, pattern=pattern or "gates", deg=float(deg) if deg else None,
                    name=f"synthetic_{pattern or 'gates'}" + (f"_{deg}deg" if deg else ""))
    if kind in ("walk", "flight", "baseline") and rest:
        path = Path(os.path.expanduser(rest))
        if not path.is_absolute():
            path = (Path.cwd() / path) if (Path.cwd() / path).exists() else REPO / path
        return dict(kind=kind, path=path, name=path.name if path.name != "csv" else path.parent.name)
    raise SystemExit(f"slam_run: {spec!r}: synthetic[:PATTERN][@DEG] | walk:RUN_DIR | flight:RUN_DIR | baseline:CASE_DIR")


def load_truth_csv(path):
    """sim/tools/rec_truth.py's csv (src == truth rows): t, the position and the attitude."""
    d = pd.read_csv(path)
    tr = d[d.src == "truth"].sort_values("t").drop_duplicates("t") if "src" in d.columns else d.sort_values("t")
    cr, sr, cp, sp_ = np.cos(tr.roll.values), np.sin(tr.roll.values), np.cos(tr.pitch.values), np.sin(tr.pitch.values)
    cy, sy = np.cos(tr["yaw"].values), np.sin(tr["yaw"].values)
    r = np.stack([np.stack([cy * cp, cy * sp_ * sr - sy * cr, cy * sp_ * cr + sy * sr], -1),
                  np.stack([sy * cp, sy * sp_ * sr + cy * cr, sy * sp_ * cr - cy * sr], -1),
                  np.stack([-sp_, cp * sr, cp * cr], -1)], -2)
    return dict(t=tr.t.values, p=tr[["pn", "pe", "pd"]].values, r=r, source=str(path))


def load(src, a, out):
    """(the Flight, its Cfg, the truth or None, notes for the summary)."""
    cfg = gs.walk_cfg() if src["kind"] in ("synthetic", "walk") else gs.Cfg()
    if a.gate_heights:
        cfg.gate_heights = a.gate_heights
    gs.apply_prior_args(cfg, a)
    truth = None
    if src["kind"] == "synthetic":
        import synthetic_walk as sw
        walk_dir = out / "input" / "walk"
        tr = sw.write_walk(walk_dir, seed=a.seed, pattern=src["pattern"], max_off_axis_deg=src["deg"], track=a.track, occlusion=a.occlusion)
        truth = dict(t=tr["t"], p=tr["p"], r=tr["r_wb"], walk=tr["walk"],
                     source=f"synthetic_walk.py (seed {a.seed}, track {a.track or 'pq1'}{', occlusion' if a.occlusion else ''}), the walk it was made from")
        fl = gs.load_walk(walk_dir, camera=a.camera, fc_attitude=a.fc_attitude)
    elif src["kind"] == "walk":
        fl = gs.load_walk(src["path"], camera=a.camera, fc_attitude=a.fc_attitude)
    elif src["kind"] == "flight":
        p = src["path"]
        csv = p / "csv" if (p / "csv").is_dir() else p
        if not ((csv / "fc_imu.csv").exists() or (csv / "fc_imu.csv.gz").exists()):
            raise SystemExit(f"slam_run: no fc_imu.csv in {csv}: export the run first (onboard/export_aigplog.py)")
        fl = gs.load_run_csv(csv)
    else:
        fl = gs.load_replay_baseline(src["path"])
    if a.truth:
        truth = load_truth_csv(a.truth)
    return fl, cfg, truth


# ================================================================================================ what went in

USABLE_WHY = ("bearing only", "range over r_max", "range under 0.3 m", "normal too steep")


def why_not_usable(fl, cfg):
    """gate_slam.usable's screen, reason by reason, for every loaded sighting ('' = usable)."""
    s = fl.sightings
    has_n = np.sqrt(s.nx ** 2 + s.ny ** 2 + s.nz ** 2) > 0.5
    nz = s.nz
    if cfg.nz_level:
        rl = gs.level(np.interp(s.t.values, fl.t_att, fl.roll), np.interp(s.t.values, fl.t_att, fl.pitch))
        nz = pd.Series(rl[:, 2, 0] * s.nx.values + rl[:, 2, 1] * s.ny.values + rl[:, 2, 2] * s.nz.values, index=s.index)
    why = np.full(len(s), "", dtype=object)
    for reason, bad in zip(USABLE_WHY, (s.bearing.values.astype(bool), (s.r > cfg.r_max).values, (s.r <= 0.3).values,
                                        (has_n & (nz.abs() > cfg.max_nz)).values)):
        why[(why == "") & bad] = reason
    return why


def write_inputs(fl, cfg, d, log):
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(np.c_[fl.t_imu, fl.f_b, fl.w_b], columns=["t", "f_x", "f_y", "f_z", "w_x", "w_y", "w_z"]).to_csv(
        d / "imu.csv.gz", index=False)
    pd.DataFrame({"t": fl.t_att, "roll_deg": np.degrees(fl.roll), "pitch_deg": np.degrees(fl.pitch)}).to_csv(
        d / "attitude.csv.gz", index=False)
    flat = fl.alt is None and fl.still is None     # a flight (a walk always has its still windows) whose FC altitude never moved:
    #                                                gate_slam.load_run_csv drops it, so the solve's only height datum is the start
    if fl.alt is not None:
        pd.DataFrame({"t": fl.t_alt, "alt_m": fl.alt}).to_csv(d / "altitude.csv.gz", index=False)
        flat = bool(np.ptp(fl.alt) < 0.05)
    if fl.still is not None:
        pd.DataFrame(fl.still, columns=["t_start", "t_end"]).to_csv(d / "still_windows.csv", index=False)
    s = fl.sightings.copy()
    s.insert(0, "loaded_row", np.arange(len(s)))
    s["excluded_by"] = why_not_usable(fl, cfg)
    s.to_csv(d / "sightings.csv.gz", index=False)
    write_json(d / "notes.json", dict(t_motion=fl.t_motion, cam_offset=fl.cam_offset, notes=fl.notes or {}))
    counts = s.excluded_by.replace("", "usable").value_counts().to_dict()
    log.say(f"input: {len(fl.t_imu)} IMU samples over {fl.t_imu[-1] - fl.t_imu[0]:.0f} s, {len(s)} sightings "
            f"({', '.join(f'{v} {k}' for k, v in counts.items())})" + (f", {len(fl.still)} standing-still windows" if fl.still is not None else ""))
    return s, flat


# ================================================================================================ the solution

def anchor(p, truth):
    """The solve's frame into the truth's: the true pose at the first keyframe, nothing fitted. A function of NED points."""
    if truth is None:
        return None
    t0 = float(p.t[0])
    pt = np.array([np.interp(t0, truth["t"], truth["p"][:, i]) for i in range(3)])
    k = int(np.clip(np.searchsorted(truth["t"], t0), 0, len(truth["t"]) - 1))
    yaw_t = math.atan2(truth["r"][k][1, 0], truth["r"][k][0, 0])
    pos, _, psi = p.poses
    rot = gs.rz(yaw_t - float(psi[0]))
    return lambda x: (rot @ (np.asarray(x, float) - pos[0]).T).T + pt, yaw_t - float(psi[0])


def write_solution(p, fl, cfg, loaded, d, truth, ref, log):
    """Everything about the solve itself. Returns a dict for the summary."""
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    r_robust, _ = p.residuals(p.x, jac=False, robust=True)
    blocks, diag = list(p.blocks), dict(p.diag)
    r_raw, _ = p.residuals(p.x, jac=False, robust=False)
    raw_diag = dict(p.diag)
    p.residuals(p.x, jac=False, robust=True)          # leave the robust view on the Problem
    n_rows = len(r_robust)
    if not blocks or blocks[-1][2] != n_rows:
        log.say(f"WARNING: the residual blocks cover {blocks[-1][2] if blocks else 0} of {n_rows} rows: the per-block costs are not reliable")
    rows = []
    for name, a, b in blocks:
        rows.append(dict(block=name, rows=b - a, cost=float(r_robust[a:b] @ r_robust[a:b]),
                         cost_without_huber=float(r_raw[a:b] @ r_raw[a:b]),
                         rms=float(np.sqrt(np.mean(r_robust[a:b] ** 2))) if b > a else float("nan")))
    rb = pd.DataFrame(rows)
    total = float(r_robust @ r_robust)
    rb["share"] = rb.cost / max(total, 1e-12)
    rb.to_csv(d / "residual_blocks.csv", index=False)
    dof = max(n_rows - p.n, 1)
    out.update(cost=total, unknowns=int(p.n), residual_rows=int(n_rows), cost_per_dof=total / dof)

    # the keyframes
    pos, vel, psi = p.poses
    roll = np.interp(p.t, fl.t_att, fl.roll)
    pitch = np.interp(p.t, fl.t_att, fl.pitch)
    kf = pd.DataFrame({"t": p.t, "n": pos[:, 0], "e": pos[:, 1], "d": pos[:, 2], "vn": vel[:, 0], "ve": vel[:, 1], "vd": vel[:, 2],
                       "yaw_deg": np.degrees(psi), "roll_deg": np.degrees(roll), "pitch_deg": np.degrees(pitch)})
    kf["standing_still"] = np.isin(np.arange(p.K), p.zi)
    kf["sightings"] = np.bincount(p.kidx, minlength=p.K)
    anc = anchor(p, truth)
    if anc is not None:
        to_world, dyaw = anc
        w = to_world(pos)
        tn = np.stack([np.interp(p.t, truth["t"], truth["p"][:, i]) for i in range(3)], 1)
        kt = np.clip(np.searchsorted(truth["t"], p.t), 0, len(truth["t"]) - 1)
        tyaw = np.arctan2(truth["r"][kt, 1, 0], truth["r"][kt, 0, 0])
        kf["true_n"], kf["true_e"], kf["true_d"], kf["true_yaw_deg"] = tn[:, 0], tn[:, 1], tn[:, 2], np.degrees(tyaw)
        kf["err_plan_m"] = np.linalg.norm(w[:, :2] - tn[:, :2], axis=1)
        kf["err_d_m"] = w[:, 2] - tn[:, 2]
        kf["err_yaw_deg"] = np.degrees(gs.wrap(psi + dyaw - tyaw))
        out["path_vs_truth"] = dict(plan_rms_m=float(np.sqrt(np.mean(kf.err_plan_m ** 2))), plan_max_m=float(kf.err_plan_m.max()),
                                    height_rms_m=float(np.sqrt(np.mean(kf.err_d_m ** 2))),
                                    yaw_rms_deg=float(np.sqrt(np.mean(kf.err_yaw_deg ** 2))),
                                    note="anchored at the true pose of the first keyframe; nothing fitted")
    kf.to_csv(d / "keyframes.csv.gz", index=False)

    # the slow nuisances
    B, W = p.B, p.W
    b = p.x[p.ib(0):p.ib(0) + 3 * B].reshape(B, 3)
    wz = p.x[p.iw(0):p.iw(0) + W]
    bz = p.x[p.ibz(0):p.ibz(0) + W]
    pd.DataFrame({"knot": np.arange(B), "t": p.t[0] + np.arange(B) * cfg.bias_knot_s, "b_x": b[:, 0], "b_y": b[:, 1], "b_z": b[:, 2]}).to_csv(
        d / "accel_bias.csv", index=False)
    pd.DataFrame({"knot": np.arange(W), "t": p.t[0] + np.arange(W) * cfg.wz_knot_s, "yaw_rate_bias_dps": np.degrees(wz),
                  "baro_offset_m": bz}).to_csv(d / "yaw_rate_and_baro.csv", index=False)
    nuis = dict(camera_tilt_deg_total=math.degrees(getattr(p, "total_tilt", p.tilt)), camera_tilt_deg_last_pass=math.degrees(p.tilt),
                camera_yaw_deg=math.degrees(p.cam_yaw), range_bias=dict(knots_m=list(p.knots), bias_m=list(p.range_bias)),
                accel_bias_knot_s=cfg.bias_knot_s, yaw_rate_knot_s=cfg.wz_knot_s)
    write_json(d / "nuisances.json", nuis)
    out["camera_tilt_deg"] = nuis["camera_tilt_deg_total"]

    # every usable sighting, and for those in the final problem its residual
    us = p.usable.reset_index(drop=True).copy()
    usable_rows = np.flatnonzero(loaded.excluded_by.values == "")
    if len(usable_rows) == len(us):
        us.insert(0, "loaded_row", usable_rows)
    else:
        log.say(f"WARNING: {len(us)} usable sightings in the solve, {len(usable_rows)} by the screen here: loaded_row left out")
    fe_label = np.asarray(p.frontend.label)
    us["frontend_landmark"] = fe_label if len(fe_label) == len(us) else -1
    lab = np.asarray(p.usable_label)
    us["landmark"] = lab
    keep = (lab >= 0) & np.isin(us.t.values, p.t)
    us["in_solve"] = keep
    ii = np.flatnonzero(keep)
    if len(ii) != len(p.s):
        log.say(f"WARNING: {len(ii)} sightings marked in the solve, the Problem has {len(p.s)}: residuals left out")
    else:
        z = p.s[["zx", "zy", "zz"]].to_numpy(float)
        zc = p.corrected(z, p.s.r.to_numpy(float))
        res = diag["sight_res"]
        cols = {"keyframe": p.kidx, "res_x": res[:, 0], "res_y": res[:, 1], "res_z": res[:, 2],
                "res_m": np.linalg.norm(res, axis=1), "white_0": diag["sight_white"][:, 0], "white_1": diag["sight_white"][:, 1],
                "white_2": diag["sight_white"][:, 2], "white_norm": np.linalg.norm(diag["sight_white"], axis=1),
                "huber_weight": diag["sight_w"] ** 2, "corr_x": zc[:, 0], "corr_y": zc[:, 1], "corr_z": zc[:, 2],
                "shared_with": p.nw}
        rl = p.rl[p.kidx]
        world = pos[p.kidx] + np.einsum("nij,nj->ni", gs.rz(psi[p.kidx]), np.einsum("nij,nj->ni", rl, zc))
        cols.update(world_n=world[:, 0], world_e=world[:, 1], world_d=world[:, 2])
        nw = np.full(len(p.s), np.nan)
        nww = np.full(len(p.s), np.nan)
        nw[p.ni] = raw_diag["normal_white"]
        nww[p.ni] = diag["normal_w"] ** 2
        cols.update(normal_white=nw, normal_huber_weight=nww)
        for k, v in cols.items():
            col = np.full(len(us), np.nan)
            col[ii] = v
            us[k] = col
        out["sightings"] = dict(usable=int(len(us)), in_solve=int(len(ii)),
                                downweighted=int((diag["sight_w"] < 0.999).sum()),
                                white_norm_median=float(np.median(np.linalg.norm(diag["sight_white"], axis=1))),
                                res_m_median=float(np.median(np.linalg.norm(res, axis=1))))
    us.to_csv(d / "sightings_solved.csv.gz", index=False)

    # the gates
    cov, chi = p.covariance()
    np.savez_compressed(d / "covariance.npz", gates=cov, cost_per_dof=chi,
                        order=np.array(["n", "e", "d", "yaw"]))
    yaws, crossings = gs.axis_directions(p)
    g = p.gates
    rows = []
    for k in range(p.G):
        mine = us[(us.landmark == k) & us.in_solve] if "white_norm" in us else us.iloc[0:0]
        rows.append(dict(landmark=k, n=g[k, 0], e=g[k, 1], d=g[k, 2], yaw_deg=math.degrees(yaws[k]),
                         sigma_n=math.sqrt(cov[k, 0, 0]), sigma_e=math.sqrt(cov[k, 1, 1]), sigma_d=math.sqrt(cov[k, 2, 2]),
                         sigma_yaw_deg=math.degrees(math.sqrt(cov[k, 3, 3])), crossings=int(crossings[k]),
                         sightings=int(len(mine)), first_seen_t=float(mine.t.min()) if len(mine) else np.nan,
                         last_seen_t=float(mine.t.max()) if len(mine) else np.nan,
                         range_min=float(mine.r.min()) if len(mine) else np.nan, range_median=float(mine.r.median()) if len(mine) else np.nan,
                         range_max=float(mine.r.max()) if len(mine) else np.nan,
                         white_norm_median=float(mine.white_norm.median()) if len(mine) else np.nan,
                         downweighted=int((mine.huber_weight < 0.999).sum()) if len(mine) else 0,
                         normals=int(np.isfinite(mine.normal_white).sum()) if len(mine) else 0))
    gt = pd.DataFrame(rows)
    if anc is not None:
        w = anc[0](g)
        gt["world_n"], gt["world_e"], gt["world_d"] = w[:, 0], w[:, 1], w[:, 2]
    sc = None
    if ref:
        sc = gs.score(p, ref)
        tab = sc["table"].copy()
        tab.to_csv(d / "score_table.csv", index=False)
        gt = gt.merge(tab.rename(columns={"lm": "landmark"}), on="landmark", how="left")
        if anc is not None:                           # against the reference as drawn, no fit (the anchor above)
            # each landmark's gate is the reference gate nearest it once anchored (one to one, within TRUTH_MATCH_M in 3D), not the
            # score's name: a course that looks the same turned round can be scored with its names swapped (gate_slam.score)
            from scipy.optimize import linear_sum_assignment
            refs, _ = gs.load_reference(ref)
            names = list(refs)
            rp = np.array([refs[n][0] for n in names])
            wp = gt[["world_n", "world_e", "world_d"]].to_numpy(float)
            dist = np.linalg.norm(wp[:, None, :] - rp[None, :, :], axis=2)
            ia, ib = linear_sum_assignment(dist)
            truth_gate = np.full(len(gt), "", dtype=object)
            for i, j in zip(ia, ib):
                if dist[i, j] < TRUTH_MATCH_M:
                    truth_gate[i] = names[j]
            gt["truth_gate"] = truth_gate
            if "gate" in gt:
                gt["score_name_agrees"] = [(not t) or (g == t) for g, t in zip(gt["gate"], truth_gate)]
                out["score_names_swapped"] = int((~gt.score_name_agrees.astype(bool)).sum())
            yaws_w = np.radians(gt.yaw_deg.to_numpy(float)) + anc[1]
            e_p, e_d, e_y = [], [], []
            for i, t in enumerate(truth_gate):
                if t:
                    r = refs[t][0]
                    e_p.append(float(np.hypot(wp[i, 0] - r[0], wp[i, 1] - r[1])))
                    e_d.append(float(wp[i, 2] - r[2]))
                    e_y.append(math.degrees(float(gs.wrap_axis(yaws_w[i] - refs[t][1]))))
                else:
                    e_p.append(np.nan)
                    e_d.append(np.nan)
                    e_y.append(np.nan)
            gt["err_plan_unfitted_m"], gt["err_d_unfitted_m"], gt["err_yaw_unfitted_deg"] = e_p, e_d, e_y
            found = int(sum(1 for t in truth_gate if t))
            out["gates_vs_truth"] = dict(found=found, reference_gates=len(names), extra_landmarks=int(len(gt) - found),
                                         missed=sorted(set(names) - set(t for t in truth_gate if t)), match_m=TRUTH_MATCH_M)
            if found:
                out["gates_unfitted_plan_rms_m"] = float(np.sqrt(np.nanmean(np.square(e_p))))
                out["gates_unfitted_height_rms_m"] = float(np.sqrt(np.nanmean(np.square(e_d))))
                out["gates_unfitted_yaw_rms_deg"] = float(np.sqrt(np.nanmean(np.square(e_y))))
    gt.to_csv(d / "gates.csv", index=False)
    out["landmarks"] = int(p.G)
    return out, sc, gt, us, kf, rb


def write_frontend(p, d):
    fe = p.frontend
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t": fe.t, "n": fe.p[:, 0], "e": fe.p[:, 1], "d": fe.p[:, 2], "vn": fe.v[:, 0], "ve": fe.v[:, 1], "vd": fe.v[:, 2],
                  "yaw_deg": np.degrees(fe.psi)}).to_csv(d / "frontend_track.csv.gz", index=False)
    lm = np.asarray(fe.landmarks).reshape(-1, 3)
    pd.DataFrame({"landmark": np.arange(len(lm)), "n": lm[:, 0], "e": lm[:, 1], "d": lm[:, 2]}).to_csv(d / "frontend_landmarks.csv", index=False)
    pd.DataFrame(p.trace).to_csv(d / "stages.csv", index=False)


# ================================================================================================ the map over time

def _prefix(fl, cfg, T, ref):
    """gate_slam.run on the sightings up to T, as plain numbers (run in a worker process)."""
    t0 = time.time()
    try:
        p = gs.run(fl, cfg, t_window=(-np.inf, T))
    except gs.NothingToMap:
        return dict(T=T, G=0, seconds=time.time() - t0, gates=[])
    cov, _ = p.covariance()
    yaws, _ = gs.axis_directions(p)
    names = {}
    out = dict(T=T, G=p.G, seconds=0.0, tilt_deg=math.degrees(getattr(p, "total_tilt", p.tilt)), cost=float(p.cost))
    if ref:
        sc = gs.score(p, ref)
        out.update(plan_rms_m=float(sc["rms_plan"]), yaw_rms_deg=float(sc["rms_yaw_deg"]))
        names = {int(r.lm): r for r in sc["table"].itertuples()}
    out["gates"] = [dict(landmark=k, n=p.gates[k, 0], e=p.gates[k, 1], d=p.gates[k, 2], yaw_deg=math.degrees(yaws[k]),
                         sigma_plan=math.sqrt(max(cov[k, 0, 0], cov[k, 1, 1])), sightings=int((p.label == k).sum()),
                         gate=(names[k].gate if k in names else ""), err_plan_m=(float(names[k].e_plan) if k in names else np.nan),
                         err_d_m=(float(names[k].e_d) if k in names else np.nan))
                    for k in range(p.G)]
    out["seconds"] = time.time() - t0
    return out


def map_over_time(fl, cfg, n, jobs, ref, d, log):
    from concurrent.futures import ProcessPoolExecutor
    s = gs.usable(fl, cfg)
    t0, t1 = float(s.t.min()), float(s.t.max())
    Ts = [t0 + (t1 - t0) * k / n for k in range(1, n + 1)]
    log.say(f"the map over time: {n} solves on the sightings so far, {jobs} at once")
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        res = list(ex.map(_prefix, [fl] * n, [cfg] * n, Ts, [ref] * n))
    summ, rows = [], []
    for k, r in enumerate(res):
        summ.append({key: r.get(key, np.nan) for key in ("T", "G", "seconds", "tilt_deg", "cost", "plan_rms_m", "yaw_rms_deg")}
                    | {"step": k + 1, "t_since_first_sighting": r["T"] - t0})
        for g in r["gates"]:
            rows.append(dict(step=k + 1, T=r["T"], **g))
    summ = pd.DataFrame(summ).rename(columns={"G": "landmarks"})
    summ.to_csv(d / "map_over_time_summary.csv", index=False)
    pd.DataFrame(rows).to_csv(d / "map_over_time.csv", index=False)
    log.say("  " + "  ".join(f"{int(r.landmarks)}" for r in summ.itertuples()) + "  landmarks at each step")
    return summ, pd.DataFrame(rows)


# ================================================================================================ plots

INK, MUTED, ACCENT, WARN, GRID = "#1f3b57", "#8a94a0", "#2a7fb8", "#d9822b", "#e3e6ea"


def plots(d, p, kf, gt, us, rb, truth_path, fe_track, mot, log):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Ellipse
    except Exception as e:                           # noqa: BLE001
        log.say(f"plots skipped: matplotlib ({e})")
        return
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    d.mkdir(parents=True, exist_ok=True)

    # the plan: east to the right, north up
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(fe_track.e, fe_track.n, color=GRID, lw=1.2, label="front end (dead reckoning)")
    ax.plot(kf.e, kf.n, color=INK, lw=1.2, label="solved path")
    if truth_path is not None:
        ax.plot(truth_path[:, 1], truth_path[:, 0], color=WARN, lw=1.0, ls="--", label="truth (anchored at the first keyframe)")
    ins = us[us.in_solve] if "world_n" in us else us.iloc[0:0]
    if len(ins):
        ax.scatter(ins.world_e, ins.world_n, s=6, color=ACCENT, alpha=0.35, lw=0, zorder=1, label="each sighting where the solve puts it")
    placed = []
    for r in gt.itertuples():
        y = math.radians(r.yaw_deg)
        hx, hy = 0.75 * math.cos(y), -0.75 * math.sin(y)       # the opening's width, across its axis (plan: e, n)
        ax.plot([r.e - hx, r.e + hx], [r.n - hy, r.n + hy], color=INK, lw=3, solid_capstyle="round")
        ax.annotate("", xy=(r.e + 0.9 * math.sin(y), r.n + 0.9 * math.cos(y)), xytext=(r.e, r.n),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1))
        ax.add_patch(Ellipse((r.e, r.n), 4 * r.sigma_e, 4 * r.sigma_n, fill=False, color=MUTED, lw=0.8))
        name = f"{r.landmark}" + (f" = {r.gate}" if hasattr(r, "gate") and isinstance(r.gate, str) else "")
        ty = r.n + 0.5
        while any(abs(r.e - pe) < 2.0 and abs(ty - pn) < 0.9 for pe, pn in placed):     # a stacked gate's label below the other's
            ty -= 1.0
        placed.append((r.e, ty))
        ax.text(r.e + 0.5, ty, name, color=INK, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("east, m (the solve's frame: the first keyframe, nose along north)")
    ax.set_ylabel("north, m")
    ax.set_title(f"The solved map: {p.G} landmarks, rings 2 sigma, arrows the way through")
    ax.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(d / "overview.png", dpi=130)
    plt.close(fig)

    # the sightings' residuals
    if len(ins):
        fig, axs = plt.subplots(2, 2, figsize=(12, 7))
        down = ins.huber_weight < 0.999
        for ax, x, lab in ((axs[0, 0], ins.t - p.t[0], "s since the first keyframe"), (axs[0, 1], ins.r, "range, m")):
            ax.scatter(x[~down], ins.white_norm[~down], s=3, color=MUTED, lw=0, label="inside the Huber bound")
            ax.scatter(x[down], ins.white_norm[down], s=5, color=WARN, lw=0, label="down-weighted")
            ax.set_xlabel(lab)
            ax.set_ylabel("whitened residual, sigmas")
            ax.set_yscale("log")
        axs[0, 0].legend(fontsize=8, frameon=False)
        w = np.r_[ins.white_0, ins.white_1, ins.white_2]
        w = w[np.isfinite(w)]
        axs[1, 0].hist(np.clip(w, -6, 6), bins=80, density=True, color=ACCENT, alpha=0.8)
        xs = np.linspace(-6, 6, 200)
        axs[1, 0].plot(xs, np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), color=INK, lw=1, label="N(0, 1)")
        axs[1, 0].set_xlabel("whitened components, sigmas (clipped at 6)")
        axs[1, 0].legend(fontsize=8, frameon=False)
        nw = ins.normal_white[np.isfinite(ins.normal_white)]
        axs[1, 1].hist(np.clip(nw, -6, 6), bins=60, density=True, color=ACCENT, alpha=0.8)
        axs[1, 1].plot(xs, np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi), color=INK, lw=1)
        axs[1, 1].set_xlabel("the normals' yaw residual, sigmas (clipped at 6)")
        fig.suptitle(f"Sightings: {len(ins)} in the solve, {int(down.sum())} down-weighted")
        fig.tight_layout()
        fig.savefig(d / "residuals.png", dpi=130)
        plt.close(fig)

    # per gate
    fig, axs = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    names = [f"{r.landmark}" + (f"\n{r.gate}" if "gate" in gt and isinstance(r.gate, str) else "") for r in gt.itertuples()]
    x = np.arange(len(gt))
    axs[0].bar(x, gt.sightings, color=ACCENT)
    axs[0].set_ylabel("sightings")
    axs[1].bar(x, 100 * np.maximum(gt.sigma_n, gt.sigma_e), color=MUTED)
    axs[1].set_ylabel("plan 1 sigma, cm")
    if "e_plan" in gt:
        axs[2].bar(x, 100 * gt.e_plan, color=INK, label="against the reference, fitted as gate_slam scores")
        if "err_plan_unfitted_m" in gt:
            axs[2].plot(x, 100 * gt.err_plan_unfitted_m, "o", color=WARN, label="against the truth, no fit")
        axs[2].legend(fontsize=8, frameon=False)
        axs[2].set_ylabel("plan error, cm")
    else:
        axs[2].bar(x, gt.white_norm_median, color=INK)
        axs[2].set_ylabel("median whitened residual")
    axs[2].set_xticks(x, names)
    fig.suptitle("Per landmark")
    fig.tight_layout()
    fig.savefig(d / "gates.png", dpi=130)
    plt.close(fig)

    # the nuisances and the cost by block
    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    ab = pd.read_csv(d.parent / "solution" / "accel_bias.csv")
    for c, col in (("b_x", INK), ("b_y", ACCENT), ("b_z", WARN)):
        axs[0, 0].plot(ab.t - p.t[0], ab[c], color=col, lw=1, label=c)
    axs[0, 0].set_title("acceleration offset (level frame), m/s^2", fontsize=9)
    axs[0, 0].legend(fontsize=8, frameon=False)
    yb = pd.read_csv(d.parent / "solution" / "yaw_rate_and_baro.csv")
    axs[0, 1].step(yb.t - p.t[0], yb.yaw_rate_bias_dps, where="post", color=INK)
    axs[0, 1].set_title("yaw-rate bias, deg/s", fontsize=9)
    axs[1, 0].step(yb.t - p.t[0], yb.baro_offset_m, where="post", color=INK)
    axs[1, 0].set_title("baro offset, m", fontsize=9)
    axs[1, 0].set_xlabel("s since the first keyframe")
    rbs = rb[rb.rows > 0].sort_values("cost")
    axs[1, 1].barh(rbs.block, rbs.cost, color=MUTED)
    axs[1, 1].set_title("cost by kind of residual (sum of squares)", fontsize=9)
    fig.tight_layout()
    fig.savefig(d / "nuisances.png", dpi=130)
    plt.close(fig)

    if mot is not None:
        summ, rows = mot
        fig, axs = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        axs[0].plot(summ.t_since_first_sighting, summ.landmarks, "o-", color=INK)
        axs[0].set_ylabel("landmarks")
        if "plan_rms_m" in summ and summ.plan_rms_m.notna().any():
            axs[1].plot(summ.t_since_first_sighting, 100 * summ.plan_rms_m, "o-", color=INK, label="plan rms, fitted")
            axs[1].set_ylabel("plan rms against the reference, cm")
        axs[1].set_xlabel("s of sightings solved")
        fig.suptitle("The map as the data comes in")
        fig.tight_layout()
        fig.savefig(d / "map_over_time.png", dpi=130)
        plt.close(fig)


# ================================================================================================ README

README = """What slam_run.py wrote ({when}). Times are the run's own clock (s); positions NED in metres in the solve's frame
(the first keyframe: nose along north, heights from it) unless a column says otherwise.

summary.json            the headline numbers, the warnings, and where everything came from (command, git, versions, Cfg)
solve.log               everything said, and the solver's own printout (each pass's iterations)
map.json, map.html      the map as gate_slam.py --out writes it, and its page (show_map.py)
score.json              what a scenario yaml judges (gate_slam.py --score-out's keys)

input/imu.csv.gz             t, f_x..z (specific force, FRD, m/s^2), w_x..z (rate, FRD, rad/s): the IMU as the solve read it
input/attitude.csv.gz        t, roll_deg, pitch_deg: the attitude the solve held fixed (a walk's own, else the FC's)
input/altitude.csv.gz        t, alt_m above the pad: the baro (a flight whose alt_m never moves has no height datum)
input/still_windows.csv      t_start, t_end: where the IMU says the drone stood still (a walk's zero-velocity windows)
input/sightings.csv.gz       every sighting loaded: loaded_row, t, r, zx..zz (the gate in the body frame), nx..nz (its normal),
                             method, ...; excluded_by: why gate_slam.usable dropped it ('' = usable)
input/notes.json             the loader's notes (a walk's camera file, the board-against-re-solve agreement, ...)
input/walk/                  a synthetic walk's run folder (synthetic sources only), with track.json (the course it was
                             made on, a course map) and truth.json (what the walk did: each gate's true crossings)

frontend/stages.csv          what each stage did: the front end's landmarks and labels, then each pass (landmarks, sightings,
                             cost, iterations, camera tilt) and each re-association
frontend/frontend_track.csv.gz   the dead reckoner's path
frontend/frontend_landmarks.csv  the landmarks it made

solution/keyframes.csv.gz    t, n e d, vn ve vd, yaw_deg, the roll and pitch held, standing_still, sightings; with a truth:
                             true_*, err_plan_m, err_d_m, err_yaw_deg (anchored at the true first keyframe, nothing fitted)
solution/gates.csv           per landmark: n e d, yaw_deg (the way through, signed by crossings), sigma_*, crossings,
                             sightings, first/last seen, ranges, median whitened residual, down-weighted, normals; with a
                             reference: gate, e_n e_e e_d e_plan e_yaw_deg axis_ok (gate_slam.score, fitted rigid in plan);
                             with a truth: world_* (the map anchored at the true first keyframe), truth_gate (the
                             reference gate nearest, one to one, within 3 m), score_name_agrees, err_plan_unfitted_m,
                             err_d_unfitted_m, err_yaw_unfitted_deg (against truth_gate, nothing fitted; the yaw as an axis)
solution/sightings_solved.csv.gz   every usable sighting as the final pass saw it (a walk's tilt folded in): loaded_row,
                             frontend_landmark, landmark (-1 none), in_solve; for those in the solve: keyframe, res_x..z (m,
                             body: the solution's gate less the measurement), res_m, white_0..2 and white_norm (sigmas),
                             huber_weight (1 inside the bound), corr_x..z (the measurement after the self-calibration),
                             shared_with (sightings sharing its error), world_n..d (where the solution puts it),
                             normal_white, normal_huber_weight
solution/residual_blocks.csv the cost by kind of residual: block, rows, cost (as minimised), cost_without_huber, rms, share
solution/accel_bias.csv      the acceleration offset's random walk (level frame), per knot
solution/yaw_rate_and_baro.csv   the yaw-rate bias (deg/s) and the baro's slow offset (m), per knot
solution/nuisances.json      the camera's tilt and yaw against the file, the range-bias curve
solution/covariance.npz      gates: (landmarks, 4, 4) over n e d yaw; cost_per_dof
solution/score_table.csv     gate_slam.score's table (with a reference)

map_over_time/               with --steps N: the solve on the sightings up to N moments. map_over_time_summary.csv (per step:
                             landmarks, plan rms, tilt, cost, seconds) and map_over_time.csv (per step and landmark)
plots/                       overview.png (the plan), residuals.png, gates.png, nuisances.png, map_over_time.png
"""


# ================================================================================================ main

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 2)[2])
    ap.add_argument("source", help="synthetic[:PATTERN][@DEG] | walk:RUN_DIR | flight:RUN_DIR | baseline:CASE_DIR")
    ap.add_argument("path", nargs="?", default=None, help="the path as its own argument instead: `walk RUN_DIR`")
    ap.add_argument("--out", default=None, help="the folder the run writes (required: no timestamped default; scenarios/slam_*.yaml pass it)")
    ap.add_argument("--reference", default=None,
                    help=f"score against this course map; 'none' skips (default: {DEFAULT_REF}, but none for a real walk)")
    ap.add_argument("--truth", default=None, metavar="CSV", help="a simulator flight's truth (sim/tools/rec_truth.py's csv)")
    ap.add_argument("--steps", type=int, default=0, help="also solve on the sightings up to N moments: the map over time (default 0)")
    ap.add_argument("--jobs", type=int, default=None, help="--steps' solves at once (default: this machine's cores - 2, at least 1; the number used is recorded in summary.json)")
    ap.add_argument("--camera", default=None, metavar="JSON", help="a walk: solve its pixels through this camera_intrinsics.json")
    ap.add_argument("--fc-attitude", action="store_true", help="a walk: roll and pitch from the FC, not the raw IMU")
    ap.add_argument("--gate-heights", default=None, metavar="H[,H...]", type=gs.parse_heights,
                    help="the course's gate stand heights, m above the floor, when known (PQ1's: 1.394,4.093); default none, "
                         "every height from the data, above the start")
    gs.add_prior_args(ap)
    ap.add_argument("--oracle", action="store_true", help="take the logged gate labels (decided against the map flown)")
    ap.add_argument("--seed", type=int, default=0, help="a synthetic walk's seed")
    ap.add_argument("--track", default=None, metavar="TRACK",
                    help="a synthetic walk's course: a tools/slam/tracks.py name (oval, slalom, lanes, figure8, stacks, big, tight), "
                         "random:SEED, pq1, or a course map file (default: PQ1's). It is also the reference unless --reference says")
    ap.add_argument("--occlusion", action="store_true", help="a synthetic walk: a gate corner behind another gate's frame is not seen")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--no-map-page", action="store_true", help="leave out map.html")
    a = ap.parse_args(argv)

    src = parse_source(a.source, a.path)
    if not a.out:
        ap.error("--out FOLDER is required: the output folder is named, not stamped (e.g. --out <local.yaml results:>/slam/<name>)")
    jobs_from = "--jobs" if a.jobs is not None else "default: cpu_count - 2"
    if a.jobs is None:
        a.jobs = max(1, (os.cpu_count() or 2) - 2)
    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    if (a.track or a.occlusion) and src["kind"] != "synthetic":
        ap.error("--track and --occlusion are for a synthetic walk")
    ref = a.reference if a.reference is not None else ("none" if src["kind"] == "walk" else DEFAULT_REF)
    if a.track and a.reference is None:
        ref = str(out / "input" / "walk" / "track.json")        # the course the walk was made on, written beside it (synthetic_walk.py)
    ref = None if ref == "none" else str(REPO / ref) if not os.path.isabs(ref) else ref
    log = Log(out / "solve.log")
    summary = dict(source=a.source, out=str(out), reference=ref, provenance=provenance(argv), warnings=[], seconds={},
                   jobs=dict(value=a.jobs, source=jobs_from))
    tick = time.time()

    def lap(name):
        nonlocal tick
        summary["seconds"][name] = round(time.time() - tick, 2)
        tick = time.time()

    log.say(f"slam_run: {a.source} -> {out}")
    fl, cfg, truth = load(src, a, out)
    summary["cfg"] = dataclasses.asdict(cfg)
    summary["truth"] = truth["source"] if truth else None
    if fl.notes and "camera" in fl.notes:             # a walk's checks, which the walk's runbook says to read first
        import io
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                gs.print_walk(fl)
        except (KeyError, TypeError):
            pass
        for line in buf.getvalue().splitlines():
            log.say(line)
    loaded, flat_alt = write_inputs(fl, cfg, out / "input", log)
    if flat_alt:
        summary["warnings"].append("the FC's altitude never moves (a simulated Betaflight has no barometer): no height datum")
    if cfg.prior_map and ref and Path(cfg.prior_map).resolve() == Path(ref).resolve():
        summary["warnings"].append(f"--prior-map is the reference ({cfg.prior_map}): the score is against the prior itself, so it "
                                   "measures nothing; score against another map or a truth")
    lap("load")

    log.say("solving (the solver's iterations go to solve.log)")
    try:
        with log.quiet():
            p = gs.run(fl, cfg, oracle=a.oracle, verbose=True)
    except gs.NothingToMap as e:
        log.say(f"nothing to map: {e}")
        summary["result"] = f"nothing to map: {e}"
        write_json(out / "summary.json", summary)
        return 2
    lap("solve")
    for st in p.trace:
        log.say("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in st.items()))

    write_frontend(p, out / "frontend")
    res, sc, gt, us, kf, rb = write_solution(p, fl, cfg, loaded, out / "solution", truth, ref, log)
    summary.update(res)
    lap("write the solution")

    write_json(out / "map.json", gs.to_map(p, str(src.get("path", a.source))))
    tilt = math.degrees(getattr(p, "total_tilt", p.tilt))
    if sc is not None:
        score = dict(plan_rms_m=float(sc["rms_plan"]), plan_rms_scaled_m=float(sc["rms_plan_scaled"]), scale=float(sc["scale"]),
                     yaw_rms_deg=float(sc["rms_yaw_deg"]), tilt_deg=tilt, landmarks=int(sc["n_lm"]), reference_gates=int(sc["n_ref"]),
                     unmatched=[int(x) for x in sc["unmatched"]], reference=ref)
        pd.set_option("display.width", 200)
        log.say(sc["table"].round(3).to_string(index=False))
        log.say(f"plan rms {score['plan_rms_m']:.3f} m rigid, {score['plan_rms_scaled_m']:.3f} m with scale {score['scale']:.4f}; "
                f"yaw rms {score['yaw_rms_deg']:.2f} deg; tilt {tilt:+.2f} deg; landmarks {score['landmarks']}/{score['reference_gates']}")
        if score["unmatched"]:
            summary["warnings"].append(f"{len(score['unmatched'])} landmarks match no reference gate: {score['unmatched']}")
        if score["landmarks"] < score["reference_gates"]:
            summary["warnings"].append(f"{score['reference_gates'] - score['landmarks']} reference gates not found")
    else:
        score = dict(landmarks=int(p.G), tilt_deg=tilt)
        pd.set_option("display.width", 200)
        g = pd.DataFrame(gs.to_map(p)["gates"])
        log.say(g[["landmark", "opening_centre_ned", "through_axis_yaw_deg", "sigma_ned_m", "sigma_yaw_deg", "crossings", "sightings"]].to_string(index=False))
        log.say(f"{p.G} landmarks; camera tilt {tilt:+.2f} deg against the file (no reference)")
    write_json(out / "score.json", score)
    summary["score"] = score
    if "path_vs_truth" in res:
        v = res["path_vs_truth"]
        log.say(f"the path against the truth, no fit: plan rms {v['plan_rms_m']:.3f} m (max {v['plan_max_m']:.2f}), "
                f"height rms {v['height_rms_m']:.3f} m, yaw rms {v['yaw_rms_deg']:.2f} deg")
    if "gates_vs_truth" in res:
        v = res["gates_vs_truth"]
        log.say(f"the gates against the truth, no fit: {v['found']}/{v['reference_gates']} found within {v['match_m']:g} m"
                + (f", missed {v['missed']}" if v["missed"] else "") + (f", {v['extra_landmarks']} extra landmarks" if v["extra_landmarks"] else "")
                + (f"; plan rms {res['gates_unfitted_plan_rms_m']:.3f} m, height rms {res['gates_unfitted_height_rms_m']:.3f} m, "
                   f"axis rms {res['gates_unfitted_yaw_rms_deg']:.2f} deg" if v["found"] else ""))
        if res.get("score_names_swapped"):
            summary["warnings"].append(f"{res['score_names_swapped']} landmarks named differently by the fitted score than by the truth")
    s_ = res.get("sightings", {})
    log.say(f"cost per degree of freedom {res['cost_per_dof']:.2f}; sightings {s_.get('in_solve', '?')} in the solve of "
            f"{s_.get('usable', '?')} usable, {s_.get('downweighted', '?')} down-weighted")

    mot = None
    if a.steps > 0:
        (out / "map_over_time").mkdir(exist_ok=True)
        mot = map_over_time(fl, cfg, a.steps, a.jobs, ref, out / "map_over_time", log)
        lap("map over time")

    if not a.no_plots:
        truth_path = None
        if truth is not None:
            k = np.arange(0, len(truth["t"]), max(1, len(truth["t"]) // 4000))
            # the truth into the solve's frame (the inverse of the anchor), to draw beside the solved path
            anc = anchor(p, truth)
            if anc is not None:
                pos0 = p.poses[0][0]
                t0 = float(p.t[0])
                pt0 = np.array([np.interp(t0, truth["t"], truth["p"][:, i]) for i in range(3)])
                truth_path = (gs.rz(-anc[1]) @ (truth["p"][k] - pt0).T).T + pos0
            pd.DataFrame({"t": truth["t"][k], "n": truth["p"][k, 0], "e": truth["p"][k, 1], "d": truth["p"][k, 2]}).to_csv(
                out / "input" / "truth_path.csv.gz", index=False)
        fe = pd.read_csv(out / "frontend" / "frontend_track.csv.gz")
        plots(out / "plots", p, kf, gt, us, rb, truth_path, fe, mot, log)
        lap("plots")
    if not a.no_map_page:
        r = subprocess.run([sys.executable, str(HERE / "show_map.py"), str(out / "map.json"), "--out", str(out / "map.html"), "--no-open"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            summary["warnings"].append(f"show_map.py failed: {r.stderr.strip()[-300:]}")
        lap("map page")

    (out / "README.txt").write_text(README.format(when=time.strftime("%Y-%m-%d %H:%M")), encoding="utf-8")
    summary["result"] = "solved"
    for w in summary["warnings"]:
        log.say(f"WARNING: {w}")
    write_json(out / "summary.json", summary)
    log.say(f"slam_run: {out} (README.txt lists every file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
