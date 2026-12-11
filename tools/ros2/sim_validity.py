#!/usr/bin/env python3
"""Predictive validity of the sim: do single-parameter detector configs rank on a sim package the
way they rank on the real flights?

    python3 tools/ros2/sim_validity.py run --package gazebo/9009_sim_X --configs CONFIGS.tsv --out DIR [--jobs 3]
    python3 tools/ros2/sim_validity.py tau --sim DIR/results.json --real REAL.tsv

THE SCORER is the V3 agent's, taken BY PATH from its worktree (`--v3-tree`, default
AIGP-PQ2-v3; the commit is recorded in every result): tools/replay/v3_labels.py's Session.records
and diff, and its adapter tools/replay/v1pv2_frames.py with `--param K=V` (budgets off, as there).
J = C6 + 0.5 C3 + 0.5 IR - 100 FP/frame; dJr is the FP-free part, C6 + 0.5 C3 + 0.5 IR, against the
default config, paired block bootstrap.

THE SIM'S LABELS are the package's own ground truth (gt_corners: labels_*.parquet at the poses the
package was rendered at), put in the real labels' form: an instance nearer than 18 m (range_m_outer,
else range_m_inner) is `pnp`, a farther one `rejected` -- the real labeller stops at 18 m (D-119), so
a far sim gate is a gate that cannot make a publication false but is not scored, as on the real
flights. v == 2 corners are scored, v == 1 (occluded, or the back face) are not, as there.

CONFIGS (TSV): name, then K=V pairs separated by spaces (none = the default; the first row must be
the default). `tau` reads the real nine-flight dJr per config name (TSV: name, dJr, lo, hi) and
reports Kendall's tau-b between the two rankings with the rankings side by side.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3_TREE = os.path.dirname(os.path.dirname(HERE))
FLIGHTLOGS = os.path.expanduser("~/flightlogs")
LABEL_MAX_RANGE_M = 18.0


def v3_modules(tree):
    sys.path.insert(0, os.path.join(tree, "tools", "replay"))
    import v3_labels
    return v3_labels, tree_commit(tree)


def tree_commit(tree):
    """The worktree's HEAD commit, read from its files (git in WSL cannot follow a worktree made on
    Windows: its .git names a C:/ path)."""
    def wsl(p):
        p = p.strip().replace("\\", "/")
        return "/mnt/" + p[0].lower() + p[2:] if len(p) > 1 and p[1] == ":" else p
    g = os.path.join(tree, ".git")
    gd = wsl(open(g).read().split("gitdir:", 1)[1]) if os.path.isfile(g) else g
    head = open(os.path.join(gd, "HEAD")).read().strip()
    if not head.startswith("ref:"):
        return head[:7]
    ref = head.split(None, 1)[1]
    common = os.path.join(gd, wsl(open(os.path.join(gd, "commondir")).read())) if os.path.exists(os.path.join(gd, "commondir")) else gd
    for base in (gd, common):
        f = os.path.join(base, ref)
        if os.path.exists(f):
            return open(f).read().strip()[:7]
    pr = os.path.join(common, "packed-refs")
    if os.path.exists(pr):
        for line in open(pr):
            if line.rstrip().endswith(" " + ref):
                return line.split()[0][:7]
    return "unknown"


def sim_labels(package_dir, sid, out_dir):
    """The package's GT labels as labels_<sid>.parquet in the real labels' form (see the docstring)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    src = [n for n in os.listdir(package_dir) if n.startswith("labels_") and n.endswith(".parquet")]
    if len(src) != 1:
        raise SystemExit(f"sim_validity: {package_dir}: {len(src)} labels parquets, want one")
    # pyarrow throughout: a pandas round trip turns the NaN corners into nulls, which the scorer
    # does not expect (the real labels carry NaN)
    t = pq.read_table(os.path.join(package_dir, src[0]))
    ro = t.column("range_m_outer").to_numpy().astype(float)
    ri = t.column("range_m_inner").to_numpy().astype(float)
    rng = np.where(np.isfinite(ro), ro, ri)
    ver = np.where(rng < LABEL_MAX_RANGE_M, "pnp", "rejected")
    t = t.set_column(t.schema.get_field_index("verified"), "verified", pa.array(ver, pa.string()))
    t = t.set_column(t.schema.get_field_index("session_id"), "session_id", pa.array([sid] * len(t), pa.string()))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"labels_{sid}.parquet")
    pq.write_table(t, path)
    fg = t.select(["frame_id", "gate_id"]).to_pandas()
    n_inst = len(fg.drop_duplicates())
    n_acc = len(fg[ver == "pnp"].drop_duplicates())
    return path, n_inst, n_acc


def read_configs(path):
    out = []
    for line in open(path):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        name, *rest = line.split("\t")
        kv = [tuple(x.split("=", 1)) for x in " ".join(rest).split() if "=" in x]
        out.append((name, kv))
    if out[0][1]:
        raise SystemExit("sim_validity: the first config must be the default (no K=V)")
    return out


def run(a):
    v3_labels, sha = v3_modules(a.v3_tree)
    pkg = os.path.join(a.flightlogs, a.package)
    meta = json.load(open(os.path.join(pkg, "meta.json"), encoding="utf-8"))
    sid = os.path.basename(os.path.normpath(a.package))
    labels_dir = os.path.join(a.out, "labels")
    lab_path, n_inst, n_acc = sim_labels(pkg, sid, labels_dir)
    calib = os.path.join(a.v3_tree, "calibration", a.drone, "camera_intrinsics.json")
    configs = read_configs(a.configs)

    def adapter(cfg):
        name, kv = cfg
        out_dir = os.path.join(a.out, name)
        pq_path = os.path.join(out_dir, sid + ".parquet")
        if os.path.exists(pq_path) and os.path.exists(pq_path[:-8] + ".json"):
            return name, pq_path, 0
        os.makedirs(out_dir, exist_ok=True)
        cmd = [sys.executable, "-s", os.path.join(a.v3_tree, "tools", "replay", "v1pv2_frames.py"), a.package, "--out", out_dir,
               "--flightlogs", a.flightlogs, "--drone", a.drone, "--calib", calib,
               "--first-frame", str(meta["video"]["first_frame"]), "--session-id", sid, "--mode", "every"]
        if a.frame_range:
            cmd += ["--frame-range", a.frame_range]
        for k, v in list(a.fixed_kv) + list(kv):
            cmd += ["--param", f"{k}={v}"]
        for _attempt in range(2):  # one retry: the adapter has crashed (SIGSEGV) once on a loaded machine
            with open(out_dir + ".log", "w") as fh:
                rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=a.v3_tree).returncode
            if rc == 0:
                break
            for f in (pq_path, pq_path[:-8] + ".json"):  # a failed run's outputs are never reused
                if os.path.exists(f):
                    os.remove(f)
        return name, pq_path, rc

    a.fixed_kv = [tuple(x.split("=", 1)) for x in (a.fixed or [])]
    with ThreadPoolExecutor(a.jobs) as ex:
        outs = list(ex.map(adapter, configs))
    bad = [(n, rc) for n, p, rc in outs if rc or not os.path.exists(p)]
    if bad:
        raise SystemExit(f"sim_validity: adapter failed for {bad}; see {a.out}/<name>.log")
    ses = v3_labels.Session(labels_dir, sid)
    recs = {n: {sid: ses.records(p)[0]} for n, p, _rc in outs}
    base_name = configs[0][0]
    res = {"package": a.package, "sid": sid, "v3_tree": a.v3_tree, "v3_commit": sha, "labels": lab_path,
           "instances": n_inst, "instances_scored_lt18m": n_acc, "fixed": a.fixed or [], "frame_range": a.frame_range,
           "base": base_name, "configs": {}}
    base_score = v3_labels.score(recs[base_name], boot=False)["all"]
    res["base_metrics"] = {k: base_score[k] for k in ("J", "C6", "C3", "IR") if k in base_score}
    for (name, kv), (_n, _p, _rc) in zip(configs[1:], outs[1:]):
        d = v3_labels.diff(recs[base_name], recs[name], recall=True)["all"]
        res["configs"][name] = {"params": [f"{k}={v}" for k, v in kv], "dJr": d["dJr"], "dJr_ci": list(d["dJr_ci"]),
                                "dJ": d["dJ"], "dJ_ci": list(d["dJ_ci"])}
        print(f"sim_validity: {name}: dJr {d['dJr']:+.4f} [{d['dJr_ci'][0]:+.4f}, {d['dJr_ci'][1]:+.4f}]  "
              f"dJ {d['dJ']:+.4f}", flush=True)
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(res, fh, indent=1)
    print(f"sim_validity: {len(configs) - 1} configs on {a.package} (v3_labels at {sha}) -> {a.out}/results.json")
    return res


def kendall_tau_b(x, y):
    """Kendall's tau-b (ties in either ranking counted as in scipy.stats.kendalltau)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    den = np.sqrt((conc + disc + tx) * (conc + disc + ty))
    return float((conc - disc) / den) if den else float("nan")


def tau_boot(x, y, n_boot=2000, seed=0):
    """Percentile 95 % CI of tau-b over configs: the configs resampled with replacement (a resampled
    duplicate is a joint tie, skipped as in tau-b)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    ts = [kendall_tau_b(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n_boot))]
    ts = np.asarray([t for t in ts if np.isfinite(t)])
    return float(np.quantile(ts, 0.025)), float(np.quantile(ts, 0.975))


def sign_agreement(real, sim):
    """On the configs whose real CI excludes 0: (sim dJr of the same sign, of those configs, and the
    same two counts where the sim's CI excludes 0 too). real: {name: (dJr, [lo, hi])}; sim: {name:
    {"dJr", "dJr_ci"}}."""
    sure = [n for n in sim if n in real and (real[n][1][0] > 0 or real[n][1][1] < 0)]
    agree = sum(np.sign(sim[n]["dJr"]) == np.sign(real[n][0]) for n in sure)
    both = [n for n in sure if sim[n]["dJr_ci"][0] > 0 or sim[n]["dJr_ci"][1] < 0]
    agree_both = sum(np.sign(sim[n]["dJr"]) == np.sign(real[n][0]) for n in both)
    return int(agree), len(sure), int(agree_both), len(both)


def tau(a):
    real = {}
    for line in open(a.real):
        if line.strip() and not line.startswith("#"):
            name, d, *ci = line.rstrip("\n").split("\t")
            real[name] = (float(d), [float(c) for c in ci])
    for path in a.sim:
        sim = json.load(open(path, encoding="utf-8"))
        names = [n for n in sim["configs"] if n in real]
        xs = [real[n][0] for n in names]
        ys = [sim["configs"][n]["dJr"] for n in names]
        t = kendall_tau_b(xs, ys)
        lo, hi = tau_boot(xs, ys, a.boot)
        nz = [i for i, n in enumerate(names) if not (xs[i] == 0 and ys[i] == 0)]
        tn = kendall_tau_b([xs[i] for i in nz], [ys[i] for i in nz])
        lon, hin = tau_boot([xs[i] for i in nz], [ys[i] for i in nz], a.boot)
        print(f"{sim['package']} (v3_labels {sim['v3_commit']}): Kendall tau-b {t:+.3f} [{lo:+.3f}, {hi:+.3f}] over "
              f"{len(names)} configs (bar 0.7); without the configs at exactly 0 in both, {tn:+.3f} [{lon:+.3f}, {hin:+.3f}] over {len(nz)}")
        ag, n_sure, ag2, n_both = sign_agreement(real, {n: sim["configs"][n] for n in names})
        print(f"sign agreement on the {n_sure} configs whose real CI excludes 0: {ag} of {n_sure}; "
              f"where the sim's CI excludes 0 too: {ag2} of {n_both}")
        rr = {n: r for r, n in enumerate(sorted(names, key=lambda n: -real[n][0]), 1)}
        sr = {n: r for r, n in enumerate(sorted(names, key=lambda n: -sim["configs"][n]["dJr"]), 1)}
        print("| config | real dJr | real rank | sim dJr [CI] | sim rank |\n|---|---|---|---|---|")
        for n in sorted(names, key=lambda n: rr[n]):
            c = sim["configs"][n]
            print(f"| {n} | {real[n][0]:+.4f} | {rr[n]} | {c['dJr']:+.4f} [{c['dJr_ci'][0]:+.4f}, {c['dJr_ci'][1]:+.4f}] | {sr[n]} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--package", required=True, help="gazebo/NNNN_sim_X under --flightlogs")
    r.add_argument("--configs", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--jobs", type=int, default=3)
    r.add_argument("--drone", default="gollum")
    r.add_argument("--fixed", nargs="*", help="K=V on every config, the default included (an arm)")
    r.add_argument("--frame-range", default=None)
    r.add_argument("--flightlogs", default=FLIGHTLOGS)
    r.add_argument("--v3-tree", default=V3_TREE)
    t = sub.add_parser("tau")
    t.add_argument("--sim", nargs="+", required=True)
    t.add_argument("--real", required=True)
    t.add_argument("--boot", type=int, default=2000, help="bootstrap draws over configs for tau-b's CI")
    a = ap.parse_args(argv)
    run(a) if a.cmd == "run" else tau(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
