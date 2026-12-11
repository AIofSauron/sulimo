#!/usr/bin/env python3
"""score_plots.py -- a solved course map against its reference course map, drawn: where each gate is, and which way it faces.

    python tools/slam/slam_run.py baseline:regression/baseline/gollum_0185 --out OUT     # first: a solve logged with a reference
    python tools/slam/score_plots.py OUT                                                # then OUT/plots/plan_error.png, heading_error.png

It reads only what slam_run.py wrote into OUT: map.json, score.json, summary.json (the source and the reference),
solution/score_table.csv (gate_slam.score's table: which landmark is which reference gate, and each one's error) and
solution/gates.csv (each landmark's own sigmas). A folder solved with no reference (`--reference none`, a real walk's
default) has no score table: solve it again with `--reference MAP`.

The map is put into the reference's frame by gate_slam.score's own rigid fit in plan (gate_slam.fit_plan on the pairs the
score matched: a rotation and a shift, no scale), and the plan rms recomputed here must equal score.json's before anything
is drawn. So the errors drawn are after that fit: they measure the map's shape, not how it is tied to the start.

plan_error.png      left: the solved flight path, each reference gate's frame (grey, 2.7 m) and an arrow from it to where the
                    solve put that gate, the arrow --plan-mag times its real length (default 20); right: the plan error per gate
heading_error.png   left: each reference gate's frame (thick grey) and the solved gate's frame on the same centre, turned by its
                    heading error x --heading-mag (default 5); right: the signed heading error per gate (+ is turned clockwise
                    seen from above), whiskers at the solve's own 1-sigma (gates.csv sigma_yaw_deg), which includes the whole
                    map's heading that the fit removes: a bar past its whisker is a real outlier

What the plots show for flight 0185, and how the solve works: docs/architecture/course-mapping.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import gate_slam as gs  # noqa: E402
from camera_measure import GATE_OUTER_HALF_M  # noqa: E402

BLUE, GREY_REF, PATH, GRID = "#257de0", "#666666", "#c9c9c9", "#e6e6e6"
TEXT, TEXT2 = "#191919", "#666666"
STACKED_M = 0.5        # reference gates closer than this in plan share one label (a stack)


def load(run_dir, reference=None):
    """Everything the plots draw, in the reference's frame. Raises SystemExit with the reason when the folder cannot be scored."""
    d = Path(run_dir).expanduser()
    for f in ("map.json", "score.json", "summary.json", "solution/gates.csv"):
        if not (d / f).is_file():
            raise SystemExit(f"score_plots: {d / f} is missing: not a slam_run.py folder")
    if not (d / "solution" / "score_table.csv").is_file():
        raise SystemExit(f"score_plots: {d} was solved with no reference, so it has no score table: "
                         "run slam_run.py again with --reference MAP")
    m = json.loads((d / "map.json").read_text(encoding="utf-8"))
    score = json.loads((d / "score.json").read_text(encoding="utf-8"))
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    ref_path = Path(reference or summary.get("reference") or "").expanduser()
    if not ref_path.is_absolute():
        ref_path = REPO / ref_path
    if not ref_path.is_file():
        raise SystemExit(f"score_plots: the reference {ref_path} is not on this machine: name it with --reference MAP")
    tab = pd.read_csv(d / "solution" / "score_table.csv", dtype={"gate": str})
    gates_csv = pd.read_csv(d / "solution" / "gates.csv").set_index("landmark")
    ref, _ = gs.load_reference(ref_path)

    names = tab.gate.tolist()
    lm = tab.lm.to_numpy(int)
    g = gates_csv.loc[lm, ["n", "e", "d"]].to_numpy(float)     # full precision (map.json rounds to 0.1 mm)
    R = np.array([ref[n][0] for n in names])
    rr, _, t, th = gs.fit_plan(g[:, :2], R[:, :2])             # gate_slam.score's final rigid fit, on its own pairs
    err = (rr @ g[:, :2].T).T + t - R[:, :2]
    e_plan = np.linalg.norm(err, axis=1)
    rms = math.sqrt(float((e_plan ** 2).mean()))
    if abs(rms - score["plan_rms_m"]) > 1e-6:
        raise SystemExit(f"score_plots: the fit here gives plan rms {rms:.6f} m and score.json {score['plan_rms_m']:.6f} m: "
                         "gate_slam.score has changed and this file has not")
    path = np.array(m.get("path_ned") or [[0.0, 0.0, 0.0]], float)[:, :2]
    return dict(
        source=str(summary.get("source", d.name)), ref_path=ref_path, score=score,
        order=[n for n in ref if n in names],                    # the reference's own order (a course map's race order)
        all_ref={n: (np.asarray(p, float), float(a)) for n, (p, a) in ref.items()},
        names=names, R=R, Ry=np.array([ref[n][1] for n in names]), err=err, e_plan=e_plan, rms=rms, th=th,
        e_yaw=tab.e_yaw_deg.to_numpy(float), n_sight=tab.n_sight.to_numpy(int),
        sig_yaw=gates_csv.loc[lm, "sigma_yaw_deg"].to_numpy(float),
        path=(rr @ path.T).T + t, start=t.copy())


def _style(plt):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.titlecolor": TEXT, "font.family": "sans-serif"})


def _figure(plt, title, subtitle):
    fig = plt.figure(figsize=(13, 9.2), dpi=150)
    gsp = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.18, left=0.06, right=0.97, top=0.88, bottom=0.15)
    ax, bx = fig.add_subplot(gsp[0]), fig.add_subplot(gsp[1])
    fig.suptitle(title, x=0.06, ha="left", fontsize=14, color=TEXT)
    fig.text(0.06, 0.925, subtitle, ha="left", fontsize=10, color=TEXT2)
    return fig, ax, bx


def _frame(ax, n_, e_, yaw, **kw):
    """A gate's frame from above: a bar across its way through, as wide as the gate."""
    dn, de = -math.sin(yaw) * GATE_OUTER_HALF_M, math.cos(yaw) * GATE_OUTER_HALF_M
    ax.plot([e_ - de, e_ + de], [n_ - dn, n_ + dn], solid_capstyle="round", **kw)


def _plan_axes(ax, s, legend_handles=None):
    """The parts both plans share: the path, the gate names, the axes, the legend below."""
    ref_xy = np.array([p[:2] for p, _ in s["all_ref"].values()])
    mid = ref_xy.mean(axis=0)
    done = set()
    for nm, (p, _) in s["all_ref"].items():
        if nm in done:
            continue
        stack = [k for k, (q, _) in s["all_ref"].items() if np.linalg.norm(q[:2] - p[:2]) < STACKED_M]
        done.update(stack)
        lab = ", ".join(stack) + (" (stacked)" if len(stack) > 1 else "")
        missing = [k for k in stack if k not in s["names"]]
        if missing:
            lab += f"  [{', '.join(missing)} not found]"
        away = (p[:2] - mid) / (np.linalg.norm(p[:2] - mid) + 1e-9)
        q = p[:2] + (3.6 if len(stack) > 1 else 2.4) * away
        ax.text(q[1], q[0], lab, ha="center", va="center", fontsize=10, color=TEXT, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    pad = 4.0
    xs = np.r_[s["path"][:, 1], ref_xy[:, 1]]
    ys = np.r_[s["path"][:, 0], ref_xy[:, 0]]
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)
    ax.set_aspect("equal")
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel(f"east, m (the reference's frame: {s['ref_path'].name})")
    ax.set_ylabel("north, m")
    ax.set_title("Plan", loc="left", fontsize=11)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT)


def _bar_axes(bx, s, xlabel, title):
    from matplotlib.ticker import MaxNLocator
    bx.xaxis.set_major_locator(MaxNLocator(integer=True))
    bx.grid(True, axis="x", color=GRID, lw=1)
    bx.set_axisbelow(True)
    bx.tick_params(axis="y", length=0, labelcolor=TEXT)
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.set_xlabel(xlabel)
    bx.set_title(title, loc="left", fontsize=11)


def plan_error(s, out, mag=20.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    sc = s["score"]
    sub = (f"Plan rms {s['rms'] * 100:.1f} cm after a rigid fit in plan ({math.degrees(s['th']):+.1f} deg and a shift, no scale); "
           f"{sc['landmarks']} landmarks, {len(s['names'])} of {sc['reference_gates']} reference gates matched. "
           f"The solve read no course map.")
    fig, ax, bx = _figure(plt, f"The solved map against {s['ref_path'].name}, from above: {s['source']}", sub)
    ax.plot(s["path"][:, 1], s["path"][:, 0], color=PATH, lw=1.5, zorder=1, label="solved path")
    first = True
    for nm, (p, a) in s["all_ref"].items():
        _frame(ax, p[0], p[1], a, color=GREY_REF, lw=3, zorder=2, label="reference gate (its frame)" if first else None)
        first = False
    for k in range(len(s["names"])):
        n_, e_ = s["R"][k, 0], s["R"][k, 1]
        ax.annotate("", xy=(e_ + mag * s["err"][k, 1], n_ + mag * s["err"][k, 0]), xytext=(e_, n_),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, mutation_scale=12, shrinkA=0, shrinkB=0), zorder=4)
    ax.plot([], [], color=BLUE, lw=2, label=f"solved gate's offset, drawn x{mag:g}")
    ax.scatter([s["start"][1]], [s["start"][0]], s=60, color=TEXT, edgecolor="white", linewidth=2, zorder=5,
               label="start (the solve's origin)")
    _plan_axes(ax, s)

    idx = [s["names"].index(n) for n in s["order"]]
    y = np.arange(len(idx))[::-1]
    vals = s["e_plan"][idx] * 100
    bx.barh(y, vals, height=0.42, color=BLUE, zorder=2)
    for yi, v in zip(y, vals):
        bx.text(v + 0.03 * max(vals.max(), 1.0), yi, f"{v:.1f}", va="center", ha="left", fontsize=9.5, color=TEXT)
    bx.axvline(s["rms"] * 100, color=TEXT2, lw=1, zorder=3)
    bx.text(s["rms"] * 100, len(idx) - 0.35, f"rms {s['rms'] * 100:.1f}", ha="center", va="bottom", fontsize=9.5, color=TEXT2)
    bx.set_yticks(y)
    bx.set_yticklabels([f"gate {n}" for n in s["order"]])
    bx.set_xlim(0, max(vals.max(), 1.0) * 1.25)
    bx.set_ylim(-0.7, len(idx) + 0.2)
    _bar_axes(bx, s, "plan error after the rigid fit, cm", "Plan error per gate")
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def heading_error(s, out, mag=5.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    yaw_rms = math.sqrt(float((s["e_yaw"] ** 2).mean()))
    sub = (f"The way through each gate, after the same rigid fit as the plan score ({math.degrees(s['th']):+.1f} deg for the whole map). "
           f"Heading rms {yaw_rms:.1f} deg over {len(s['names'])} gates.")
    fig, ax, bx = _figure(plt, f"Each gate's heading in the solved map against {s['ref_path'].name}: {s['source']}", sub)
    ax.plot(s["path"][:, 1], s["path"][:, 0], color=PATH, lw=1.5, zorder=1, label="solved path")
    for k in range(len(s["names"])):
        n_, e_ = s["R"][k, 0], s["R"][k, 1]
        _frame(ax, n_, e_, s["Ry"][k], color=GREY_REF, lw=5, zorder=2, label="reference gate (its frame)" if k == 0 else None)
        _frame(ax, n_, e_, s["Ry"][k] + math.radians(mag * s["e_yaw"][k]), color=BLUE, lw=2, zorder=3,
               label=f"solved gate, its heading error drawn x{mag:g}" if k == 0 else None)
    for nm, (p, a) in s["all_ref"].items():                    # a reference gate the solve did not find: its frame alone
        if nm not in s["names"]:
            _frame(ax, p[0], p[1], a, color=GREY_REF, lw=5, zorder=2)
    _plan_axes(ax, s)

    idx = [s["names"].index(n) for n in s["order"]]
    y = np.arange(len(idx))[::-1]
    vals, sig, ns = s["e_yaw"][idx], s["sig_yaw"][idx], s["n_sight"][idx]
    bx.barh(y, vals, height=0.42, color=BLUE, zorder=2, label="heading error")
    bx.errorbar(np.zeros(len(y)), y, xerr=sig, fmt="none", ecolor=TEXT2, elinewidth=1, capsize=3, zorder=3,
                label="the solve's own 1-sigma, about 0")
    for yi, v, sg in zip(y, vals, sig):
        edge = max(abs(v), sg) + 0.3                          # past the bar or the whisker, whichever reaches further
        bx.text(edge if v >= 0 else -edge, yi, f"{v:+.1f} deg", va="center", ha="left" if v >= 0 else "right", fontsize=9.5, color=TEXT)
    bx.axvline(0, color=TEXT2, lw=1, zorder=1)
    lim = max(8.0, 2.0 * math.ceil((max(np.abs(vals).max(), sig.max()) + 2.5) / 2.0))
    bx.set_xlim(-lim, lim)
    bx.set_yticks(y)
    bx.set_yticklabels([f"gate {n}  ({c} sightings)" for n, c in zip(s["order"], ns)])
    bx.set_ylim(-0.8, len(idx) - 0.2)
    _bar_axes(bx, s, "heading error, deg (+ is turned clockwise, seen from above)", "Heading error per gate")
    leg = bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9.5)
    for txt in leg.get_texts():
        txt.set_color(TEXT)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("run_dir", help="a slam_run.py output folder, solved with a reference")
    ap.add_argument("--out", default=None, help="the folder the PNGs go in (default: RUN_DIR/plots)")
    ap.add_argument("--reference", default=None, metavar="MAP",
                    help="the course map the folder was scored against, when summary.json's path is not on this machine")
    ap.add_argument("--plan-mag", type=float, default=20.0, help="plan_error.png's arrows, times their real length (default 20)")
    ap.add_argument("--heading-mag", type=float, default=5.0, help="heading_error.png's turns, times the real error (default 5)")
    a = ap.parse_args(argv)
    s = load(a.run_dir, a.reference)
    out = Path(a.out).expanduser() if a.out else Path(a.run_dir).expanduser() / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plan_error(s, out / "plan_error.png", a.plan_mag)
    heading_error(s, out / "heading_error.png", a.heading_mag)
    order = [s["names"].index(n) for n in s["order"]]
    print(pd.DataFrame(dict(gate=s["order"], e_n_cm=s["err"][order, 0] * 100, e_e_cm=s["err"][order, 1] * 100,
                            e_plan_cm=s["e_plan"][order] * 100, e_yaw_deg=s["e_yaw"][order], sigma_yaw_deg=s["sig_yaw"][order],
                            sightings=s["n_sight"][order])).round(2).to_string(index=False))
    print(f"plan rms {s['rms'] * 100:.1f} cm (score.json agrees); heading rms {math.sqrt(float((s['e_yaw'] ** 2).mean())):.2f} deg; "
          f"the fit turned the map {math.degrees(s['th']):+.2f} deg")
    print(f"wrote {out / 'plan_error.png'} and {out / 'heading_error.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
