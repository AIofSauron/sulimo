#!/usr/bin/env python3
"""The course map (SLAM) on courses that are not PQ1, against their truth.

Every track (tools/slam/tracks.py) walked by synthetic_walk.py in every pattern, with and without a detector that cannot see a gate
side-on, each walk solved by slam_run.py exactly as a real walk is (gate_slam.run with walk_cfg; nothing in the solve reads the
course), and then every gate compared with where it really stands.

    python tools/slam/track_study.py --out DIR                        # the whole study
    python tools/slam/track_study.py --out DIR --tracks oval,lanes --patterns full --off-axis 60 --seeds 0,1,2
    python tools/slam/track_study.py --out DIR --report-only          # the tables and the figures again, from DIR/runs

The comparison is in the start's own frame, with nothing fitted: the map anchored at the walk's true first keyframe
(slam_run.anchor), and each landmark matched one to one to the true gate nearest it within 3 m (slam_run.TRUTH_MATCH_M). A true gate
with no landmark is missed; a landmark with no true gate is extra. The way through: a gate the walk really went through should be
crossed in the map the same way; a gate it did not go through should not be crossed in the map at all.

Writes DIR/runs/NAME/ (slam_run's folder, one per walk), DIR/results.csv (a row per walk), DIR/gates.csv (a row per true gate per
walk), DIR/summary.md and DIR/plots/. A walk already solved in DIR/runs is not run again (--force runs it again).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tracks as T  # noqa: E402

TILT_ERROR_DEG = 3.51           # synthetic_walk.TILT_ERROR: the mount's true error against gollum's file
PATTERNS = ("gates", "open", "full")
INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#1f3b57", "#8a94a0", "#e3e6ea", "#2a78d6", "#eb6834", "#1baf7a"


def run_name(track, pattern, deg, seed, occlusion):
    return f"{track.replace(':', '')}_{pattern}_{'any' if deg is None else f'{deg:g}deg'}_s{seed}" + ("" if occlusion else "_seethrough")


def one(spec, root, force):
    """slam_run.py on one synthetic walk. Returns (name, exit code, seconds)."""
    track, pattern, deg, seed, occ = spec
    name = run_name(*spec)
    out = root / "runs" / name
    if not force and (out / "summary.json").exists():
        return name, 0, 0.0
    out.mkdir(parents=True, exist_ok=True)
    src = f"synthetic:{pattern}" + ("" if deg is None else f"@{deg:g}")
    cmd = [sys.executable, str(HERE / "slam_run.py"), src, "--track", track, "--seed", str(seed), "--out", str(out), "--no-plots", "--no-map-page"]
    if occ:
        cmd.append("--occlusion")
    t0 = time.time()
    with open(out / "console.txt", "w", encoding="utf-8") as fh:
        rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=3600).returncode
    return name, rc, time.time() - t0


# ------------------------------------------------------------------------------------------------ reading a walk's result
def read_run(d):
    """(one row for results.csv, rows for gates.csv) from a slam_run folder of a synthetic walk."""
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    walk = json.loads((d / "input" / "walk" / "truth.json").read_text(encoding="utf-8"))
    sight_t = pd.read_csv(d / "input" / "walk" / "csv" / "walk_sight.csv", usecols=["t_cap"]).t_cap
    imu_t0 = float(pd.read_csv(d / "input" / "walk" / "csv" / "fc_imu.csv", usecols=["t_sent"], nrows=1).t_sent.iloc[0])
    row = dict(run=d.name, track=walk["track"], pattern=walk["pattern"], off_axis_deg=walk["max_off_axis_deg"], seed=walk["seed"],
               occlusion=walk["occlusion"], openings=len(walk["gates"]), walk_s=walk["duration_s"], walk_m=walk["path_length_m"],
               sightings=walk["sightings"], first_sight_s=float(sight_t.min()) - imu_t0 if len(sight_t) else np.nan,
               status=s.get("result", "?"), solve_s=s.get("seconds", {}).get("solve", np.nan))
    gates_rows = []
    if s.get("result") != "solved":
        row.update(found=0, missed=len(walk["gates"]), extra=0)
        for g in walk["gates"]:
            gates_rows.append(dict(run=d.name, track=walk["track"], pattern=walk["pattern"], off_axis_deg=walk["max_off_axis_deg"],
                                   seed=walk["seed"], gate=g["name"], found=False))
        return row, gates_rows
    gt = pd.read_csv(d / "solution" / "gates.csv")
    kf = pd.read_csv(d / "solution" / "keyframes.csv.gz", nrows=1)
    dyaw = math.radians(float(kf.true_yaw_deg.iloc[0] - kf.yaw_deg.iloc[0]))
    vt = s.get("gates_vs_truth", {})
    sc = s.get("score", {})
    row.update(landmarks=int(s.get("landmarks", len(gt))), found=int(vt.get("found", 0)), missed=len(vt.get("missed", [])),
               missed_gates=" ".join(vt.get("missed", [])), extra=int(vt.get("extra_landmarks", 0)),
               plan_rms_cm=100 * s.get("gates_unfitted_plan_rms_m", np.nan), height_rms_cm=100 * s.get("gates_unfitted_height_rms_m", np.nan),
               axis_rms_deg=s.get("gates_unfitted_yaw_rms_deg", np.nan), fitted_plan_rms_cm=100 * sc.get("plan_rms_m", np.nan),
               scale=sc.get("scale", np.nan), tilt_err_deg=s.get("camera_tilt_deg", np.nan) - TILT_ERROR_DEG,
               path_rms_cm=100 * s.get("path_vs_truth", {}).get("plan_rms_m", np.nan),
               path_max_cm=100 * s.get("path_vs_truth", {}).get("plan_max_m", np.nan),
               names_swapped=int(s.get("score_names_swapped", 0)))
    by_truth = {t: r for _, r in gt.iterrows() if isinstance(t := r.get("truth_gate"), str) and t}
    plan_e, right, wrong, unseen, false_x, z = [], 0, 0, 0, 0, []
    for g in walk["gates"]:
        name = g["name"]
        c = np.array(g["opening_centre_ned"])
        a = np.array(g["through_axis_ned"])
        net = sum(g["crossings"])
        r = by_truth.get(name)
        rec = dict(run=d.name, track=walk["track"], pattern=walk["pattern"], off_axis_deg=walk["max_off_axis_deg"], seed=walk["seed"],
                   gate=name, height_m=-c[2], truth_sightings=g["sightings"], walked_through=bool(net), found=r is not None)
        if r is not None:
            e = np.array([r.world_n - c[0], r.world_e - c[1], r.world_d - c[2]])
            cy, sy = math.cos(dyaw), math.sin(dyaw)
            s_n = math.hypot(cy * r.sigma_n, sy * r.sigma_e)
            s_e = math.hypot(sy * r.sigma_n, cy * r.sigma_e)
            way = math.radians(r.yaw_deg) + dyaw
            err_way = math.degrees((way - math.atan2(a[1], a[0]) + math.pi) % (2 * math.pi) - math.pi)
            rec.update(err_n_cm=100 * e[0], err_e_cm=100 * e[1], err_d_cm=100 * e[2], err_plan_cm=100 * math.hypot(e[0], e[1]),
                       err_axis_deg=r.err_yaw_unfitted_deg, sigma_plan_cm=100 * math.hypot(s_n, s_e), sigma_d_cm=100 * r.sigma_d,
                       z_n=e[0] / s_n, z_e=e[1] / s_e, z_d=e[2] / r.sigma_d, sightings=int(r.sightings), map_crossings=int(r.crossings))
            plan_e.append(math.hypot(e[0], e[1]))
            z += [e[0] / s_n, e[1] / s_e]
            if net and r.crossings:
                ok = abs(err_way) < 90.0 if net > 0 else abs(err_way) > 90.0
                rec["way_through"] = "right" if ok else "WRONG"
                right += ok
                wrong += not ok
            elif net:
                rec["way_through"] = "not crossed in the map"
                unseen += 1
            elif r.crossings:
                rec["way_through"] = "FALSE crossing"
                false_x += 1
            else:
                rec["way_through"] = "not walked through"
        gates_rows.append(rec)
    row.update(plan_max_cm=100 * max(plan_e) if plan_e else np.nan, walked_through=sum(1 for g in walk["gates"] if sum(g["crossings"])),
               way_right=right, way_wrong=wrong, way_unseen=unseen, false_crossings=false_x,
               z_rms=float(np.sqrt(np.mean(np.square(z)))) if z else np.nan)
    return row, gates_rows


# ------------------------------------------------------------------------------------------------ the report
def cell(r):
    if r is None:
        return ""
    if r.status != "solved":
        return "no map"
    txt = f"{r.found}/{r.openings}, {r.plan_rms_cm:.1f} / {r.fitted_plan_rms_cm:.1f} cm"
    if r.extra:
        txt += f", +{r.extra}"
    return txt


def summary_md(res, out):
    """The tables: found and plan rms per track, pattern and detector (seed 0, occlusion on), then each run's numbers."""
    base = res[(res.seed == 0) & res.occlusion]
    dets = sorted(base.off_axis_deg.unique(), key=lambda x: (-1 if pd.isna(x) else x))
    lines = ["| Track | " + " | ".join(f"{p}, {'any angle' if pd.isna(d) else f'{d:g} deg'}" for d in dets for p in PATTERNS) + " |",
             "|---|" + "---|" * (len(dets) * len(PATTERNS))]
    for tr in T.STUDY:
        if tr not in set(base.track):
            continue
        cells = []
        for d in dets:
            for p in PATTERNS:
                m = base[(base.track == tr) & (base.pattern == p) & ((base.off_axis_deg.isna()) if pd.isna(d) else (base.off_axis_deg == d))]
                cells.append(cell(m.iloc[0]) if len(m) else "")
        lines.append(f"| {tr} | " + " | ".join(cells) + " |")
    cols = ["run", "openings", "walk_s", "first_sight_s", "sightings", "landmarks", "found", "missed_gates", "extra", "plan_rms_cm", "plan_max_cm", "height_rms_cm",
            "axis_rms_deg", "fitted_plan_rms_cm", "tilt_err_deg", "path_rms_cm", "walked_through", "way_right", "way_wrong", "false_crossings",
            "z_rms", "names_swapped"]
    t = res[[c for c in cols if c in res]].copy()

    def fmt(v):
        if isinstance(v, float):
            return "" if not np.isfinite(v) else f"{v:.2f}"
        return "" if v is None else str(v)

    table = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    table += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)]
    body = "\n".join(lines)
    (out / "summary.md").write_text("Each cell: true gates found / openings; the plan rms against the truth in the start's frame with nothing fitted / and fitted rigid in plan (gate_slam.score: the map's shape), cm; +N extra landmarks.\n\n"
                                    + body + "\n\n" + "\n".join(table) + "\n", encoding="utf-8")
    return body


def plots(root, res, gates):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (root / "plots").mkdir(exist_ok=True)
    plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 9,
                         "axes.titlesize": 10, "axes.titlecolor": INK})

    # 1. each track's map against its truth, the full walkthrough with the 60 deg detector
    sel = res[(res.pattern == "full") & (res.off_axis_deg == 60) & (res.seed == 0) & res.occlusion & (res.status == "solved")]
    tracks = [t for t in T.STUDY if t in set(sel.track)]
    if tracks:
        cols = 4
        rows_ = math.ceil(len(tracks) / cols)
        fig, axs = plt.subplots(rows_, cols, figsize=(4.2 * cols, 4.2 * rows_))
        for ax, tr in zip(np.ravel(axs), tracks):
            r = sel[sel.track == tr].iloc[0]
            d = root / "runs" / r.run
            # the arrows drawn long enough to see: the largest at most an eighth of the course's span, at a round factor
            span = float(np.ptp(np.array([g["opening_centre_ned"][:2] for g in json.loads(
                (d / "input" / "walk" / "truth.json").read_text(encoding="utf-8"))["gates"]]), axis=0).max())
            big_e = max(float(np.nanmax(gates[gates.run == r.run].err_plan_cm.to_numpy(float))) / 100.0, 1e-3)
            exag = next(f for f in (100, 50, 20, 10, 5, 2, 1) if f * big_e <= span / 8.0 or f == 1)
            walk = json.loads((d / "input" / "walk" / "truth.json").read_text(encoding="utf-8"))
            kf = pd.read_csv(d / "solution" / "keyframes.csv.gz")
            ax.plot(kf.true_e, kf.true_n, color=MUTED, lw=0.6, alpha=0.7, zorder=1)
            gg = gates[gates.run == r.run].set_index("gate")
            for g in walk["gates"]:
                c, a = np.array(g["opening_centre_ned"]), np.array(g["through_axis_ned"])
                s0, s1 = T._segment(c, a)
                high = -c[2] > 2.2
                ax.plot([s0[1], s1[1]], [s0[0], s1[0]], color=INK, lw=2.4 if not high else 1.4, ls="-" if not high else (0, (2, 1)), zorder=2,
                        solid_capstyle="round")
                rec = gg.loc[g["name"]] if g["name"] in gg.index else None
                if rec is None or not rec.found:
                    ax.plot(c[1], c[0], "x", color=ORANGE, ms=9, mew=2, zorder=4)
                    continue
                en, ee = rec.err_n_cm / 100 * exag, rec.err_e_cm / 100 * exag
                ax.annotate("", xy=(c[1] + ee, c[0] + en), xytext=(c[1], c[0]),
                            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4, mutation_scale=8), zorder=3)
            ax.plot(0, 0, marker="s", color=INK, ms=5, zorder=4)
            ax.set_title(f"{tr}: {r.found}/{r.openings} found, {r.plan_rms_cm:.1f} cm rms, max {r.plan_max_cm:.1f} (arrows {exag:g}x)")
            ax.set_aspect("equal", adjustable="datalim")
            ax.grid(color=GRID, lw=0.6)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        for ax in np.ravel(axs)[len(tracks):]:
            ax.axis("off")
        fig.suptitle("The full walkthrough (60° detector, frames hide what is behind them): true gates in ink (dashed: above reach), "
                     "the walk in grey,\nthe map's plan error at each gate as an orange arrow, drawn long by the factor in its title; x: a gate not found. "
                     "East right, north up, m; the start is the square.", color=INK, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(root / "plots" / "tracks_full_60deg.png", dpi=110)
        plt.close(fig)

    # 2. the plan error by track, pattern and detector
    base = res[(res.seed == 0) & res.occlusion]
    dets = sorted(base.off_axis_deg.unique(), key=lambda x: (-1 if pd.isna(x) else x))
    if len(base):
        order = [t for t in T.STUDY if t in set(base.track)]
        fig, axs = plt.subplots(2, len(dets), figsize=(6.2 * len(dets), 2 * (0.42 * len(order) + 1.4)), sharey=True, sharex=True,
                                squeeze=False)
        colors = {"gates": BLUE, "open": ORANGE, "full": AQUA}
        offs = {"gates": -0.22, "open": 0.0, "full": 0.22}
        what = (("plan_rms_cm", "against the truth in the start's frame, nothing fitted"),
                ("fitted_plan_rms_cm", "fitted rigid in plan: the map's shape (gate_slam.score)"))
        for row_, (col, label) in enumerate(what):
            for ax, d in zip(axs[row_], dets):
                m = base[base.off_axis_deg.isna()] if pd.isna(d) else base[base.off_axis_deg == d]
                for p in PATTERNS:
                    q = m[m.pattern == p].set_index("track")
                    ts_ = [t for t in order if t in q.index]
                    ys = [order.index(t) + offs[p] for t in ts_]
                    xs = [q.loc[t][col] if q.loc[t].status == "solved" else np.nan for t in ts_]
                    ax.scatter(xs, ys, s=34, color=colors[p], edgecolor="white", linewidth=1.0, label=p, zorder=3)
                    for t, x, y in zip(ts_, xs, ys):
                        r = q.loc[t]
                        if r.status != "solved" or r.missed or r.extra:
                            txt = "no map" if r.status != "solved" else f"{r.found}/{r.openings}" + (f" +{r.extra}" if r.extra else "")
                            ax.annotate(txt, (x if np.isfinite(x) else 0.1, y), xytext=(5, -3), textcoords="offset points", color=INK,
                                        fontsize=7)
                ax.set_xscale("log")
                ax.grid(axis="x", color=GRID, lw=0.6, which="both")
                ax.set_xlabel(f"gates' plan rms, cm: {label}")
                if row_ == 0:
                    ax.set_title("detector sees any angle" if pd.isna(d) else f"no sighting over {d:g}° off a gate's axis")
                ax.tick_params(length=0)
                for sp in ("top", "right", "left"):
                    ax.spines[sp].set_visible(False)
        axs[0][0].set_yticks(range(len(order)))
        axs[0][0].set_yticklabels(order)
        axs[0][0].set_ylim(len(order) - 0.5, -0.5)          # the first track at the top; the axes share it, so set once
        axs[0][0].legend(title="walk", frameon=False, loc="lower right")
        fig.tight_layout()
        fig.savefig(root / "plots" / "plan_rms.png", dpi=110)
        plt.close(fig)


def report(root):
    rows, grows = [], []
    for d in sorted((root / "runs").iterdir()):
        if (d / "summary.json").exists() and (d / "input" / "walk" / "truth.json").exists():
            r, g = read_run(d)
            rows.append(r)
            grows += g
    res, gates = pd.DataFrame(rows), pd.DataFrame(grows)
    res.to_csv(root / "results.csv", index=False)
    gates.to_csv(root / "gates.csv", index=False)
    body = summary_md(res, root)
    plots(root, res, gates)
    return res, gates, body


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--out", required=True, help="the study's folder")
    ap.add_argument("--tracks", default=",".join(T.STUDY), help=f"comma-separated (default: {','.join(T.STUDY)})")
    ap.add_argument("--patterns", default=",".join(PATTERNS), help="comma-separated: gates, open, full, middle")
    ap.add_argument("--off-axis", default="any,60", help="comma-separated detector limits, deg; 'any' for none (default any,60)")
    ap.add_argument("--seeds", default="0", help="comma-separated walk seeds (noise, footsteps; default 0)")
    ap.add_argument("--see-through", action="store_true", help="frames hide nothing (synthetic_walk's default); the study's default hides")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="walks solved at once (default: half the cores)")
    ap.add_argument("--force", action="store_true", help="solve a walk again even when its folder has a result")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    root = Path(os.path.expanduser(a.out))
    (root / "runs").mkdir(parents=True, exist_ok=True)
    if not a.report_only:
        specs = [(tr, p, None if d == "any" else float(d), int(s), not a.see_through)
                 for tr in a.tracks.split(",") for p in a.patterns.split(",") for d in a.off_axis.split(",") for s in a.seeds.split(",")]
        print(f"{len(specs)} walks, {a.jobs} at once -> {root}", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(a.jobs) as ex:
            for i, (name, rc, secs) in enumerate(ex.map(lambda sp: one(sp, root, a.force), specs), 1):
                print(f"[{i}/{len(specs)} {time.time() - t0:5.0f} s] {name}: " + ("already solved" if secs == 0 and rc == 0 else
                      f"exit {rc}, {secs:.0f} s"), flush=True)
    res, _, body = report(root)
    print(body)
    print(f"{root}: results.csv, gates.csv, summary.md, plots/")


if __name__ == "__main__":
    main()
