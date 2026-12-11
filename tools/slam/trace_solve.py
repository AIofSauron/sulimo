#!/usr/bin/env python3
"""trace_solve.py -- step through the course-map solve (gate_slam.run) stage by stage, saying what each stage kept and dropped.

    python tools/slam/trace_solve.py baseline:regression/baseline/gollum_0185     # flight 0185, in the repository (about 30 s)
    python tools/slam/trace_solve.py flight:RUN_DIR                               # any flight exported to csv/
    python tools/slam/trace_solve.py walk:RUN_DIR                                 # a hand-carried walk
    python tools/slam/trace_solve.py synthetic --out DIR                          # the rehearsal walk, made into DIR

The sources are slam_run.py's, loaded by slam_run.load with the same Cfg (walk_cfg for a walk or a synthetic walk). Stages 1-5
call gate_slam's own functions in run()'s order and print what each did; stage 6 is gate_slam.run itself, and the front end's
counts above are checked against its trace. They must agree: if they do not, run() has changed and this file has not, and the
exit code is 1. Nothing here changes a number.

Nothing here reads the course map before stage 6's score. The `logged_as` column of the landmark table is what the flight's own
onboard fusion called each sighting (mapgate's gate and status), printed only to name the landmarks for the reader; the solve
never reads it. A walk logs none, so its column says '-'.

What each stage is, and why: docs/architecture/course-mapping.md. slam_run.py writes the same solve's numbers to files.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import gate_slam as gs  # noqa: E402
import slam_run  # noqa: E402


def head(title):
    print(f"\n=== {title}")


def trace(fl, cfg, ref):
    """Print every stage of gate_slam.run(fl, cfg) and return (the solved Problem, the checks against run()'s own trace)."""
    pd.set_option("display.width", 220)

    head("0. what was loaded")
    s0 = fl.sightings
    print(f"sightings: {len(s0)}, {s0.t.min():.1f}-{s0.t.max():.1f} s, by method:")
    print(s0.method.value_counts().to_string())
    cols = [c for c in ("t", "r", "zx", "zy", "zz", "nx", "ny", "nz", "method", "reproj_px", "bearing") if c in s0.columns]
    print("each sighting is the gate's centre in the body frame (zx forward, zy right, zz down, m) and its normal; three of them:")
    print(s0[cols].iloc[np.linspace(0, len(s0) - 1, 3).astype(int)].round(3).to_string())
    if fl.notes and "camera" in fl.notes:
        print("a walk: every fix above was re-solved from its corner pixels through the camera file (camera_measure.py):")
        gs.print_walk(fl)

    head("1. the flight's IMU, attitude and baro")
    hz = len(fl.t_imu) / max(fl.t_imu[-1] - fl.t_imu[0], 1e-9)
    print(f"IMU {len(fl.t_imu)} samples, {fl.t_imu[0]:.1f}-{fl.t_imu[-1]:.1f} s ({hz:.0f} Hz); attitude {len(fl.t_att)} samples")
    if fl.alt is not None:
        print(f"baro {len(fl.alt)} readings, {fl.alt.min():+.2f} to {fl.alt.max():+.2f} m from the start")
    else:
        print("baro: none (the FC's altitude never moved): no height datum but the start")
    print(f"first motion: {fl.t_motion:.2f} s; before it the drone is at rest on the pad")
    if fl.still is not None:
        print(f"standing-still windows: {len(fl.still)}, {float((fl.still[:, 1] - fl.still[:, 0]).sum()):.0f} s (zero velocity)")

    head("2. usable(): the screen, on nothing but what the detector reported")
    why = slam_run.why_not_usable(fl, cfg)
    for reason in slam_run.USABLE_WHY:
        print(f"  dropped, {reason}: {int((why == reason).sum())}")
    s = gs.usable(fl, cfg)
    assert len(s) == int((why == "").sum())
    print(f"usable: {len(s)} in {s.t.nunique()} frames, by method:")
    print(s.method.value_counts().to_string())
    if "cxx" in s.columns:
        print("noise: each fix's own covariance from its pixels (camera_measure.py), plus Cfg.cam_* for what pixels cannot know")
    else:
        sa, sc = gs.sigmas(s, cfg)
        print(f"noise: the fixed model, along the ray {cfg.sa0 * 100:.0f} cm + {cfg.sa1 * 100:.1f} cm/m, across {cfg.sc0 * 100:.0f} cm + "
              f"{cfg.sc1 * 100:.1f} cm/m, x{cfg.method_scale}; medians {np.median(sa):.3f} m along and {np.median(sc):.3f} m across at "
              f"{s.r.median():.1f} m")

    head("3. Imu: the whole flight integrated once")
    imu = gs.Imu(fl)
    print(f"gyro bias, from the pad (deg/s): {np.degrees(imu.wb0).round(3).tolist()}")
    print(f"gravity the pad reads: {np.linalg.norm(imu.gravity):.3f} m/s^2; yaw integrated over the flight: {math.degrees(imu.psi[-1]):.1f} deg")

    head("4. frontend(): dead reckoning on the IMU, each sighting matched to a landmark by where it lands")
    fe = gs.frontend(fl, s, imu, cfg)
    label = gs.dedupe(s, fe.label)
    print(f"frames {len(fe.t)}; landmarks made {len(fe.landmarks)}; sightings matched {int((label >= 0).sum())} "
          f"(one per landmark per frame)")
    cnt, secs, passes = gs.support(s, label, len(fe.landmarks))
    kept = (secs >= cfg.min_support_s) | (cnt >= 20)
    rows = []
    for j, lm in enumerate(fe.landmarks):
        i = label == j
        named = s.logged_gate[i & (s.logged_status == "matched")] if "logged_status" in s.columns else pd.Series([], dtype=str)
        named = named[named.astype(str) != ""]
        rows.append(dict(lm=j, n=lm[0], e=lm[1], d=lm[2], sightings=int(cnt[j]), seconds=secs[j], passes=int(passes[j]),
                         kept=bool(kept[j]), logged_as=(named.value_counts().index[0] if len(named) else "-")))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"kept {int(kept.sum())} (seen for >= {cfg.min_support_s:g} s, or >= 20 times); the rest dropped")
    keep = np.flatnonzero(kept)
    remap = -np.ones(len(fe.landmarks), int)
    remap[keep] = np.arange(len(keep))
    gates = fe.landmarks[keep]
    label = np.where(label >= 0, remap[np.clip(label, 0, None)], -1)
    merged, mlabel = gs.merge_landmarks(gates, label, cfg)
    groups = {}
    for k in range(len(gates)):
        new = mlabel[label == k]
        if len(new):
            groups.setdefault(int(new[0]), []).append(k)
    for members in groups.values():
        if len(members) > 1:
            fe_ids = [int(keep[k]) for k in members]
            a, b = gates[members[0]], gates[members[1]]
            print(f"merged: front-end landmarks {fe_ids} are one gate ({np.linalg.norm(a[:2] - b[:2]):.2f} m apart in plan, "
                  f"{abs(a[2] - b[2]):.2f} m in height; the rule is < {cfg.merge_m:g} m in plan and < 1.3 m in height)")
    label2 = gs.dedupe(s, mlabel)
    print(f"after merge_landmarks: {len(merged)} landmarks, {int((label2 >= 0).sum())} sightings matched")

    head("5. the back end's problem, as pass 1 builds it")
    t_kf = gs.keyframes(fe.t, cfg)
    on_kf = np.isin(s.t.values, t_kf) & (label2 >= 0)
    print(f"keyframes: {len(t_kf)} (>= {cfg.kf_dt:g} s apart, empty ones across gaps over {cfg.max_gap:g} s) from {len(fe.t)} frames")
    print(f"sightings in the solve: those in a keyframe's frame, {int(on_kf.sum())} of the {int((label2 >= 0).sum())} matched")
    p0, v0 = gs._interp_state(t_kf, fe.t, fe.p), gs._interp_state(t_kf, fe.t, fe.v)
    psi0 = np.interp(t_kf, fe.t, fe.psi)
    prob = gs.Problem(fl, imu, replace(cfg, sig_z=None), t_kf, p0, v0, psi0, s, label2, merged)
    _, J = prob.residuals(prob.x)
    print(f"unknowns {prob.n}: 7 x {prob.K} keyframes (position, velocity, yaw), 3 x {prob.B} accel-bias knots, {prob.W} yaw-rate "
          f"knots, {prob.W} baro-offset knots, 4 x {prob.G} gates (position, yaw), the camera's tilt and yaw"
          + (f", {prob.nk} range-bias knots" if prob.nk else ""))
    print(f"residual rows {J.shape[0]}; Jacobian non-zeros {J.nnz}")
    print(f"correlated sightings: each shares its error with a median {np.median(prob.nw):.0f} (max {prob.nw.max():.0f}); "
          f"its sigma is multiplied by the square root")
    print(f"normals used: {len(prob.ni)} (range <= {cfg.rn_max:g} m); zero-velocity keyframes: {len(prob.zi)}; baro rows: {len(prob.bi)}")

    head("6. gate_slam.run(): the front end again, then the passes of solve and re-match")
    p = gs.run(fl, cfg)
    for st in p.trace:
        print("  " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in st.items()))
    fe0 = p.trace[0]
    checks = dict(landmarks=(len(fe.landmarks), fe0["landmarks"]), kept=(len(merged), fe0["kept"]),
                  labelled=(int((label2 >= 0).sum()), fe0["labelled"]), usable=(len(s), fe0["usable"]))
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    print("the front end above agrees with run()'s: " + ("yes" if not bad else f"NO: {bad} (this trace, run())"))
    cov, chi = p.covariance()
    _, crossings = gs.axis_directions(p)
    print(f"final: {p.G} gates; camera tilt {math.degrees(getattr(p, 'total_tilt', p.tilt)):+.2f} deg against the file; "
          f"cost {p.cost:.0f}, {chi:.2f} per degree of freedom; crossings per gate {crossings.tolist()}")
    print(pd.DataFrame(gs.to_map(p)["gates"])[["landmark", "opening_centre_ned", "through_axis_yaw_deg", "sigma_ned_m", "sigma_yaw_deg",
                                              "crossings", "sightings"]].to_string(index=False))
    if ref:
        head(f"7. the score against {ref} (read only now)")
        sc = gs.score(p, ref)
        print(sc["table"].round(3).to_string(index=False))
        print(f"plan rms {sc['rms_plan']:.3f} m rigid, {sc['rms_plan_scaled']:.3f} m with scale {sc['scale']:.4f}; yaw rms "
              f"{sc['rms_yaw_deg']:.2f} deg; the fit turned the map {sc['rot_deg']:+.2f} deg; landmarks {sc['n_lm']}/{sc['n_ref']}")
    return p, checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("source", help="synthetic[:PATTERN][@DEG] | walk:RUN_DIR | flight:RUN_DIR | baseline:CASE_DIR (slam_run.py's)")
    ap.add_argument("path", nargs="?", default=None, help="the path as its own argument instead: `walk RUN_DIR`")
    ap.add_argument("--out", default=None, help="a synthetic walk only: the folder it is made into")
    ap.add_argument("--reference", default=None,
                    help=f"score against this course map at the end; 'none' skips (default: {slam_run.DEFAULT_REF}, none for a real walk)")
    ap.add_argument("--camera", default=None, metavar="JSON", help="a walk: solve its pixels through this camera_intrinsics.json")
    ap.add_argument("--fc-attitude", action="store_true", help="a walk: roll and pitch from the FC, not the raw IMU")
    ap.add_argument("--gate-heights", default=None, metavar="H[,H...]", type=gs.parse_heights,
                    help="the course's stand heights, m above the floor, when known (PQ1's: 1.394,4.093); default none")
    ap.add_argument("--seed", type=int, default=0, help="a synthetic walk's seed")
    ap.add_argument("--track", default=None, metavar="TRACK", help="a synthetic walk's course (slam_run.py --track)")
    ap.add_argument("--occlusion", action="store_true", help="a synthetic walk: a corner behind another gate's frame is not seen")
    a = ap.parse_args(argv)

    src = slam_run.parse_source(a.source, a.path)
    out = None
    if src["kind"] == "synthetic":
        if not a.out:
            ap.error("a synthetic walk is made into --out DIR")
        out = Path(a.out).expanduser()
        out.mkdir(parents=True, exist_ok=True)
    elif a.track or a.occlusion:
        ap.error("--track and --occlusion are for a synthetic walk")
    a.truth = None
    ref = a.reference if a.reference is not None else ("none" if src["kind"] == "walk" else slam_run.DEFAULT_REF)
    if a.track and a.reference is None:
        ref = str(out / "input" / "walk" / "track.json")
    ref = None if ref == "none" else str(REPO / ref) if not Path(ref).is_absolute() else ref

    print(f"trace_solve: {a.source}" + (f" (reference {ref})" if ref else " (no reference)"))
    fl, cfg, _ = slam_run.load(src, a, out)
    try:
        _, checks = trace(fl, cfg, ref)
    except gs.NothingToMap as e:
        print(f"nothing to map: {e}")
        return 2
    return 0 if all(v[0] == v[1] for v in checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
