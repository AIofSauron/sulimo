#!/usr/bin/env python3
"""Time the course spline for the generic quad model, fly it, and show it in Gazebo.

    python3 -s tools/quad/fly.py fit --out /tmp/quad8            # fit, fly, check, plot: flight.npz, fit.png
    python3 -s tools/quad/fly.py gazebo /tmp/quad8/flight.npz     # the flight in Gazebo, recorded (gz_show.py)
    python3 -s tools/quad/fly.py sweep --out /tmp/sweep          # the time against the tilt limit, the gates in
                                                                 # the picture against the camera's tilt

`fit`:
  1. the course path the tracker flies (course_path.CoursePath: the hover approach from
     (0, 0, -hover_alt) joined onto the race spline of pq1_knots.json), to its stop or to
     --stop-after-gate;
  2. timed for the model (timing.py): the fastest profile the limits allow, smoothed, and every
     state and rotor speed it needs (differential flatness);
  3. flown: the model (model.py, RK4 at 1 kHz) under the geometric controller (control.py),
     from a hover at the path's start, the trajectory's own feed-forward and the controller's
     feedback, then a second of hover at the end;
  4. checked: the tracking error, the rotors against their range, and the prop circle against
     each gate's frame (the four members round the opening, as native/sim/quad_plant.cpp and
     Gazebo's world draw them): a clearance under zero is a strike; and the drone's camera
     (camera.py: --camera's calibration, --cam-tilt up) on the flown attitude: each crossing's
     gate in the picture on its approach;
  5. written: flight.npz (the flown states at 100 Hz, the reference, the gates, the camera),
     summary.txt, fit.png.

`sweep`: `fit`'s first two steps for each tilt limit in --tilt (a process each), then the camera's
view for each tilt in --cam-tilt, on the reference's attitude (the flight follows it to a few
centimetres) or, with --fly, on the flown one: sweep.txt and sweep.png.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import camera                    # noqa: E402
import model                     # noqa: E402
import timing                    # noqa: E402
from control import Geometric    # noqa: E402

GATE = dict(outer=2.69875, inner=1.4986, depth=0.10)   # as built (tools/ros2/bundle.py sim.gate)


def course(hover_alt, knots="nominal", stop_after_gate=None, stop_past_m=2.0):
    import course_path
    return course_path.CoursePath([0.0, 0.0, -hover_alt], course_path.race_path(knots),
                                  stop_after_gate=stop_after_gate, stop_past_m=stop_past_m)


def gates():
    import map_fusion
    return map_fusion.load_map()


def clearance(p, gate_list, radius, frame=GATE):
    """Per gate, the least distance (m) between the prop circle (a sphere of `radius` round each
    position of p, (N, 3) NED) and the frame's four members, and the index where it falls.
    Under zero is a strike."""
    wm = (frame["outer"] - frame["inner"]) / 2.0
    off = frame["inner"] / 2.0 + wm / 2.0
    d2 = frame["depth"] / 2.0
    # in the gate's frame: x along the through-axis, y left of travel, z up
    members = [((0.0, 0.0, off), (d2, frame["outer"] / 2, wm / 2)), ((0.0, 0.0, -off), (d2, frame["outer"] / 2, wm / 2)),
               ((0.0, off, 0.0), (d2, wm / 2, frame["inner"] / 2)), ((0.0, -off, 0.0), (d2, wm / 2, frame["inner"] / 2))]
    up = np.array([0.0, 0.0, -1.0])
    out = []
    for g in gate_list:
        ax = np.array([g["axis"][0], g["axis"][1], 0.0])
        ax /= np.linalg.norm(ax)
        left = np.cross(up, ax)
        rel = p - np.asarray(g["p"], float)
        loc = np.stack([rel @ ax, rel @ left, rel @ up], axis=1)
        d = np.full(len(p), np.inf)
        for c, half in members:
            gap = np.maximum(np.abs(loc - np.array(c)) - np.array(half), 0.0)
            d = np.minimum(d, np.linalg.norm(gap, axis=1))
        k = int(np.argmin(d))
        out.append((g["label"], float(d[k] - radius), k))
    return out


def simulate(P, tr, hold_s=1.0, dt=None):
    """The model under the geometric controller along the sampled trajectory tr (timing.Fit.sample),
    stepped at the trajectory's own rate, from a hover at its start; then `hold_s` at its end.
    Returns the states (N, 17) and the controller."""
    dt = dt or tr["dt"]
    ctl = Geometric(P)
    n_tr = len(tr["t"])
    n = n_tr + int(round(hold_s / dt))
    keys = ("p", "v", "a", "w", "w_dot", "xb")
    x = model.hover_state(P, tr["p"][0], float(tr["yaw"][0]))
    X = np.empty((n, 17))
    zero = np.zeros(3)
    for k in range(n):
        i = min(k, n_tr - 1)
        ref = {key: tr[key][i] for key in keys}
        if k >= n_tr:                       # the hold: at rest at the last point
            ref["v"] = ref["a"] = ref["w"] = ref["w_dot"] = zero
        X[k] = x
        x = model.step(P, x, ctl(x, ref), dt)
    return X, ctl


def camera_frames(tr, X=None, hz=30.0):
    """The camera's frames along the trajectory, `hz` a second: their indices into tr and each one's
    station, position and attitude (the flown ones from the states X, else the reference's)."""
    idx = np.arange(0, len(tr["t"]), max(int(round(1.0 / (hz * tr["dt"]))), 1))
    if X is None:
        return idx, tr["s"][idx], tr["p"][idx], tr["R"][idx]
    return idx, tr["s"][idx], X[idx, 0:3], np.array([model.rot(q) for q in X[idx, 6:10]])


def plot(path_fit, tr, X, P, gate_list, out_png, cam=None, vis=None, t_cam=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = path_fit
    t_fly = np.arange(len(X)) * tr["dt"]
    n_tr = len(tr["t"])
    err = np.linalg.norm(X[:n_tr, 0:3] - tr["p"], axis=1)
    tilt_fly = np.degrees([model.tilt(q) for q in X[::10, 6:10]])
    rows = 3 if vis is None else 4
    fig, ax = plt.subplots(rows, 2, figsize=(15, 13 * rows / 3))
    a = ax[0, 0]
    a.plot(f.s, np.minimum(f.v_mvc, f.lim.v_max), color="0.75", lw=1, label="max-velocity curve")
    a.plot(f.s, f.v_bb, color="tab:orange", lw=1, label="bang-bang (fastest)")
    a.plot(f.s, f.v, color="tab:blue", lw=2, label="smoothed (flown)")
    for name, sg in f.path.s_gate.items():
        if f.s[0] <= sg <= f.s[-1]:
            a.axvline(sg, color="tab:red", lw=0.5, alpha=0.5)
    a.set(xlabel="s along the path (m)", ylabel="speed (m/s)", title=f"speed profile: {f.duration:.1f} s, red = gate knots")
    a.legend(loc="upper right", fontsize=8)
    a.set_ylim(0, max(np.max(f.v) * 1.4, 1.0))
    a = ax[0, 1]
    sc = a.scatter(tr["p"][::20, 1], tr["p"][::20, 0], c=tr["speed"][::20], s=3, cmap="viridis")
    a.plot(X[::20, 1], X[::20, 0], color="k", lw=0.6, alpha=0.6, label="flown")
    for g in gate_list:
        c, ax_ = np.asarray(g["p"]), np.asarray(g["axis"])
        lft = np.array([-ax_[1], ax_[0]]) * GATE["outer"] / 2
        a.plot([c[1] - lft[1], c[1] + lft[1]], [c[0] - lft[0], c[0] + lft[0]], color="tab:red", lw=3)
        a.annotate(g["label"], (c[1], c[0]), textcoords="offset points", xytext=(4, 4), fontsize=8, color="tab:red")
    a.set(xlabel="east (m)", ylabel="north (m)", title="plan: the reference coloured by speed, the flown path black")
    a.set_aspect("equal")
    fig.colorbar(sc, ax=a, label="m/s")
    a = ax[1, 0]
    for i in range(4):
        a.plot(tr["t"], tr["omega"][:, i], lw=0.8, label=f"rotor {i} (reference)")
    a.plot(t_fly, X[:, 13:17].max(axis=1), color="k", lw=0.5, alpha=0.5, label="flown, largest")
    a.axhline(P.omega_max, color="tab:red", ls="--", lw=1)
    a.axhline(P.omega_min, color="tab:red", ls="--", lw=1)
    a.axhline(P.omega_hover, color="0.6", ls=":", lw=1)
    a.set(xlabel="t (s)", ylabel="rad/s", title="rotor speeds against the range (dashed) and the hover (dotted)")
    a.legend(loc="lower right", fontsize=7, ncol=2)
    a = ax[1, 1]
    a.plot(tr["t"], tr["tilt_deg"], label="tilt, reference")
    a.plot(t_fly[::10], tilt_fly, lw=0.7, label="tilt, flown")
    a.axhline(f.lim.tilt_max_deg, color="tab:red", ls="--", lw=1)
    a2 = a.twinx()
    a2.plot(tr["t"], np.degrees(np.linalg.norm(tr["w"], axis=1)), color="tab:green", lw=0.6, alpha=0.7)
    a2.set_ylabel("body rate, reference (deg/s)", color="tab:green")
    a.set(xlabel="t (s)", ylabel="deg", title="tilt and body rate")
    a.legend(loc="upper left", fontsize=8)
    a = ax[2, 0]
    a.plot(tr["t"], err * 100)
    a.set(xlabel="t (s)", ylabel="cm", title=f"tracking error |p - p_ref|: median {np.median(err) * 100:.1f} cm, "
                                             f"max {np.max(err) * 100:.1f} cm")
    a = ax[2, 1]
    a.plot(f.s, -f.geo(f.s)[:, 2], color="0.5", label="path height")
    a.plot(tr["s"], -X[:n_tr, 2], color="k", lw=0.6, label="flown height")
    for name, sg in f.path.s_gate.items():
        if f.s[0] <= sg <= f.s[-1]:
            a.axvline(sg, color="tab:red", lw=0.5, alpha=0.5)
    a.set(xlabel="s along the path (m)", ylabel="height (m)", title="height along the path")
    a.legend(fontsize=8)
    if vis is not None:
        a = ax[3, 0]
        v, ok = vis["v"], vis["in_"]
        a.axhspan(0, cam.height, color="tab:green", alpha=0.08, label="the picture")
        a.scatter(t_cam[ok], v[ok], s=2, color="tab:green", label="the centre in the picture")
        a.scatter(t_cam[~ok], np.clip(v[~ok], -cam.height, 2 * cam.height), s=2, color="tab:red", label="out of it")
        a.set_ylim(2 * cam.height, -cam.height)
        a.set(xlabel="t (s)", ylabel="v (pixels, down)",
              title=f"the next crossing's gate in the picture, flown: the camera {cam.tilt_deg:.1f} deg up")
        a.legend(loc="lower right", fontsize=7)
        a = ax[3, 1]
        rows_ = vis["crossings"]
        x = np.arange(len(rows_))
        a.bar(x - 0.2, [r[3] * 100 if r[2] else 0 for r in rows_], 0.4, label="seen (the centre)")
        a.bar(x + 0.2, [r[4] * 100 if r[2] else 0 for r in rows_], 0.4, label="whole (the four corners)")
        a.set_xticks(x, [r[1] for r in rows_], fontsize=7)
        a.set(xlabel="crossing (gate)", ylabel="% of its approach's frames", ylim=(0, 105),
              title=f"each gate in the picture on its approach ({vis['near_m']:g}-{vis['far_m']:g} m)")
        a.legend(loc="lower right", fontsize=7)
    fig.suptitle(f"{P.summary()}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def yaw_report(heading, tr, X):
    """The handoff law's lines: its fixes, the gates the nose was on and when, how far off the gate
    the nose pointed, and how often the fake vision had that gate on the FLOWN attitude."""
    gate, off = tr["yaw_gate"], tr["nose_off_gate_deg"]
    on = gate != ""
    step = max(int(round(1.0 / (30.0 * tr["dt"]))), 1)           # the camera's 30 a second, flown
    n_on = n_seen = 0
    for k in range(0, len(tr["t"]), step):
        if gate[k]:
            n_on += 1
            n_seen += gate[k] in heading.seen(X[k, 0:3], model.rot(X[k, 6:10]))
    seq = " ".join(lab for _, _, lab in tr["handoffs"])
    return [f"yaw         {tr['heading_law']}: {tr['n_fixes']} fixes; the nose went to {len(tr['handoffs'])} gates in turn: {seq}",
            f"            the nose off the gate it is on (plan): median {np.nanmedian(off[on]):.1f} deg, 95th pct "
            f"{np.nanpercentile(off[on], 95):.1f} deg; that gate seen by {heading.vision} (flown) {n_seen / max(n_on, 1):.0%} of the time"]


def limits(a, tilt_max_deg):
    return timing.Limits(thrust_frac=a.thrust_frac, thrust_min=a.thrust_min, tilt_max_deg=tilt_max_deg, v_max=a.v_max,
                         smooth_s=a.smooth_s, smooth_m=a.smooth_m, rate_max_dps=a.rate_max, lowpass_hz=a.lowpass_hz,
                         lowpass=a.lowpass)


def heading_for(a, path, cam):
    """--yaw's heading source: None (the path's own) or the handoff law, its fixes from --vision."""
    if a.yaw != "handoff":
        return None
    import handoff
    return handoff.Heading(path, rate_dps=a.yaw_dps, camera=cam if a.vision == "camera" else None)


def cmd_fit(a):
    P = model.load(a.params)
    lim = limits(a, a.tilt_max)
    path = course(a.hover_alt, knots=a.knots, stop_after_gate=a.stop_after_gate)
    cam = camera.load(a.camera, a.cam_tilt)
    t0 = time.time()
    f = timing.fit(path, P, lim)
    heading = heading_for(a, path, cam)
    tr = f.sample(a.rate, heading=heading)
    t_fit = time.time() - t0
    t0 = time.time()
    X, ctl = simulate(P, tr)
    t_sim = time.time() - t0
    n_tr = len(tr["t"])
    err = np.linalg.norm(X[:n_tr, 0:3] - tr["p"], axis=1)
    gl = gates()
    clr = clearance(X[:, 0:3], gl, P.radius)
    clr_ref = clearance(tr["p"], gl, P.radius)
    tilt_fly = np.degrees([model.tilt(q) for q in X[::10, 6:10]])
    idx, s_cam, p_cam, R_cam = camera_frames(tr, X)
    vis = camera.visibility(cam, path, s_cam, p_cam, R_cam)
    lines = [P.summary(), ""] + f.report(tr) + [
        "",
        f"flown       the model under the geometric controller, RK4 at {a.rate:.0f} Hz: tracking error median "
        f"{np.median(err) * 100:.1f} cm, 95th pct {np.percentile(err, 95) * 100:.1f} cm, max {np.max(err) * 100:.1f} cm "
        f"(at t {tr['t'][int(np.argmax(err))]:.2f} s); tilt max {np.max(tilt_fly):.1f} deg; rotors "
        f"{X[:, 13:17].min():.0f}-{X[:, 13:17].max():.0f} rad/s; a rotor saturated on {ctl.saturated} of {len(X)} ticks",
        f"end         {np.linalg.norm(X[-1, 0:3] - tr['p'][-1]) * 100:.1f} cm from the last point after the hold, "
        f"{np.linalg.norm(X[-1, 3:6]):.2f} m/s",
    ]
    if heading is not None:
        lines += yaw_report(heading, tr, X)
    lines += camera.report(cam, vis)
    lines += [
        f"gates       the prop circle (radius {P.radius:.3f} m) against each frame: least clearance, flown (reference)",
    ]
    for (lab, d, k), (_, d_ref, _) in zip(clr, clr_ref):
        lines.append(f"              gate {lab:>3}: {d:6.3f} m  ({d_ref:6.3f} m){'   STRIKE' if d < 0 else ''}")
    worst = min(clr, key=lambda c: c[1])
    lines.append(f"            {'no strike' if worst[1] >= 0 else 'STRUCK'}: the least {worst[1]:.3f} m, gate {worst[0]}")
    lines.append(f"compute     fit {t_fit:.1f} s, flight {t_sim:.1f} s")
    text = "\n".join(lines)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    dec = int(round(1.0 / (100.0 * tr["dt"])))
    yaw_gate = tr.get("yaw_gate", np.full(len(tr["t"]), ""))
    np.savez_compressed(os.path.join(a.out, "flight.npz"),
                        t=np.arange(0, len(X), dec) * tr["dt"], x=X[::dec],
                        t_ref=tr["t"][::dec], p_ref=tr["p"][::dec], v_ref=tr["v"][::dec], speed_ref=tr["speed"][::dec],
                        yaw_ref=tr["yaw"][::dec], omega_ref=tr["omega"][::dec], yaw_gate=yaw_gate[::dec],
                        yaw_mode=a.yaw,
                        path_pts=f.geo(f.s[::10]), path_speed=f.v[::10],
                        gate_p=np.array([g["p"] for g in gl]), gate_axis=np.array([g["axis"] for g in gl]),
                        gate_label=np.array([g["label"] for g in gl]),
                        cam_name=cam.name, cam_K=np.array([cam.fx, cam.fy, cam.cx, cam.cy]),
                        cam_size=np.array([cam.width, cam.height]), cam_tilt_deg=cam.tilt_deg, cam_offset=cam.offset,
                        arm=P.arm, prop_d=P.prop_d, summary=text)
    plot(f, tr, X, P, gl, os.path.join(a.out, "fit.png"), cam, vis, tr["t"][idx])
    print(f"\nwritten     {a.out}/flight.npz, summary.txt, fit.png")
    return 0 if (worst[1] >= 0 and f.feasible(tr)) else 1


def _sweep_one(job):
    """One tilt limit of the sweep, in a process of its own: timed, sampled (and flown with --fly),
    then the camera's view for each of its camera tilts."""
    a, tilt, cam_tilts = job
    P = model.load(a.params)
    path = course(a.hover_alt, knots=a.knots, stop_after_gate=a.stop_after_gate)
    cams = [camera.load(a.camera, c) for c in cam_tilts]
    f = timing.fit(path, P, limits(a, tilt))
    tr = f.sample(a.rate, heading=heading_for(a, path, cams[0]))
    out = dict(tilt=tilt, time=f.duration, bb=f._bb_time(), v_top=float(np.max(tr["speed"])), feasible=f.feasible(tr),
               omega=(float(tr["omega"].min()), float(tr["omega"].max())), tilt_ref=float(np.max(tr["tilt_deg"])))
    X = None
    if a.fly:
        X, ctl = simulate(P, tr)
        n = len(tr["t"])
        out.update(err_max=float(np.max(np.linalg.norm(X[:n, 0:3] - tr["p"], axis=1))), saturated=ctl.saturated,
                   ticks=len(X), clearance=min(c[1] for c in clearance(X[:, 0:3], gates(), P.radius)))
    _, s, p, R = camera_frames(tr, X)
    out["cams"] = {cam.tilt_deg: camera.visibility(cam, path, s, p, R) for cam in cams}
    for v in out["cams"].values():
        for key in ("k", "v", "in_"):                      # what the table and the plot do not need
            del v[key]
    return out


def cmd_sweep(a):
    from multiprocessing import Pool
    tilts = [float(x) for x in a.tilt.split(",")]
    cam_tilts = [None if x.strip() == "file" else float(x) for x in a.cam_tilt.split(",")]
    # the handoff law's fixes from the camera depend on its tilt: then a run for each pair
    per = [[c] for c in cam_tilts] if (a.yaw == "handoff" and a.vision == "camera") else [cam_tilts]
    jobs = [(a, t, cs) for t in tilts for cs in per]
    t0 = time.time()
    with Pool(min(len(jobs), a.jobs or os.cpu_count() or 1)) as pool:
        runs = pool.map(_sweep_one, jobs)
    by_tilt = {}                                           # a tilt's runs as one row: the worst of their flights
    for r in runs:
        row = by_tilt.setdefault(r["tilt"], dict(r, cams={}))
        row["cams"].update(r["cams"])
        row["feasible"] &= r["feasible"]
        row["omega"] = (min(row["omega"][0], r["omega"][0]), max(row["omega"][1], r["omega"][1]))
        if a.fly:
            row.update(err_max=max(row["err_max"], r["err_max"]), saturated=max(row["saturated"], r["saturated"]),
                       clearance=min(row["clearance"], r["clearance"]))
    rows = [by_tilt[t] for t in tilts]
    cts = sorted(rows[0]["cams"])
    cam0 = camera.load(a.camera, cts[0])
    head = (f"{'tilt':>5} {'time':>6} {'bang':>6} {'top':>5} {'rotors':>10} {'ok':>3}"
            + (f" {'err':>5} {'sat':>6} {'clear':>6}" if a.fly else "") + " |"
            + "".join(f" {c:>5.1f}" for c in cts) + " |" + "".join(f" {c:>5.1f}" for c in cts))
    lines = [f"sweep       {model.load(a.params).summary()}",
             f"            yaw {a.yaw}" + (f" ({a.yaw_dps:g} deg/s, fixes from {a.vision})" if a.yaw == "handoff" else "")
             + f"; thrust {a.thrust_frac:.0%}, floor {a.thrust_min:.2f} g, smoothing {a.smooth_s:g} s, path-rate "
             f"{a.rate_max:g} deg/s, v_max {a.v_max:g} m/s; the camera {cam0.describe(tilt=False)}, on the "
             f"{'flown' if a.fly else 'reference'} attitude",
             "            time on the path (s; bang-bang unsmoothed), top speed (m/s), the rotors' range (rad/s) and "
             "whether it fits theirs" + ("; flown: the largest tracking error (cm), rotor ticks saturated, the least "
                                         "clearance (m)" if a.fly else ""),
             "            then each crossing's gate in the picture on its approach (3-15 m), % of the frames, at "
             "each camera tilt (deg up): seen (its centre) | whole (its four corners)",
             "", head]
    for r in rows:
        line = (f"{r['tilt']:5.1f} {r['time']:6.2f} {r['bb']:6.2f} {r['v_top']:5.1f} "
                f"{r['omega'][0]:4.0f}-{r['omega'][1]:4.0f} {'yes' if r['feasible'] else 'NO':>4}")
        if a.fly:
            line += f" {r['err_max'] * 100:5.1f} {r['saturated']:6d} {r['clearance']:6.3f}"
        line += " |" + "".join(f" {r['cams'][c]['seen']:5.0%}" for c in cts)
        line += " |" + "".join(f" {r['cams'][c]['whole']:5.0%}" for c in cts)
        lines.append(line)
    lines.append(f"\ncompute     {len(jobs)} runs in {time.time() - t0:.0f} s")
    text = "\n".join(lines)
    print(text)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sweep.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    ax[0].plot(tilts, [r["time"] for r in rows], "o-", label="smoothed (flown)")
    ax[0].plot(tilts, [r["bb"] for r in rows], "o--", color="0.6", label="bang-bang (the limits' floor)")
    ax[0].set(xlabel="tilt limit (deg)", ylabel="time on the path (s)", title="the course's time against the tilt limit")
    ax[0].legend()
    for r in rows:
        ln, = ax[1].plot(cts, [r["cams"][c]["seen"] * 100 for c in cts], "o-", label=f"tilt {r['tilt']:g}: seen")
        ax[1].plot(cts, [r["cams"][c]["whole"] * 100 for c in cts], "s:", color=ln.get_color(), alpha=0.7)
    ax[1].set(xlabel="camera tilt, up (deg)", ylabel="% of the approach frames", ylim=(0, 100),
              title="each gate in the picture on its approach: seen (solid), whole (dotted)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "sweep.png"), dpi=110)
    plt.close(fig)
    print(f"written     {a.out}/sweep.txt, sweep.png")
    return 0


def trajectory_arguments(p):
    """The options fit and sweep share: the airframe, the path, the timing's limits but the tilt,
    the heading, the camera."""
    p.add_argument("--params", default=os.path.join(HERE, "quad8.yaml"), help="the airframe (default: quad8.yaml)")
    p.add_argument("--hover-alt", type=float, default=1.35, help="m: the path starts at (0, 0, -this), as runs/gazebo.yaml")
    p.add_argument("--knots", default="nominal",
                   help="the line: course_path's 'nominal' (flight_client/pq1_knots.json) or a knots file (line.py's)")
    p.add_argument("--stop-after-gate", default=None, help="end past this gate knot (gate_0 .. gate_22); default the whole course")
    p.add_argument("--thrust-frac", type=float, default=timing.Limits.thrust_frac)
    p.add_argument("--thrust-min", type=float, default=timing.Limits.thrust_min,
                   help="x g: the upward thrust's floor (more leaves the rotors more torque where the path goes over a top)")
    p.add_argument("--v-max", type=float, default=timing.Limits.v_max, help="m/s")
    p.add_argument("--smooth-s", type=float, default=timing.Limits.smooth_s, help="s: the speed smoothing window at speed")
    p.add_argument("--smooth-m", type=float, default=timing.Limits.smooth_m, help="m: ... and at least this long")
    p.add_argument("--rate-max", type=float, default=timing.Limits.rate_max_dps, help="deg/s: the body rate the path's curvature rate may ask for")
    p.add_argument("--lowpass", choices=("gauss", "butter"), default=timing.Limits.lowpass,
                   help="its kind: a Gaussian (keeps the limits), or the Butterworth used until 2026-10-13")
    p.add_argument("--lowpass-hz", type=float, default=timing.Limits.lowpass_hz, help="the timed position's zero-phase low-pass")
    p.add_argument("--rate", type=float, default=1000.0, help="Hz: the trajectory's clock and the model's step")
    p.add_argument("--yaw", choices=("tangent", "handoff"), default="tangent",
                   help="the heading: the path's own, or the stack's handoff law on its fake vision (handoff.py)")
    p.add_argument("--yaw-dps", type=float, default=45.0,
                   help="deg/s: handoff's slew (--course-yaw-dps; 45 is what the stack flies, at 1.5 m/s)")
    p.add_argument("--vision", choices=("cone", "camera"), default="cone",
                   help="--yaw handoff's fixes: the stack's fake (the cone: 35 deg either side of the nose, no height) "
                        "or the camera's picture")
    p.add_argument("--camera", default="gollum",
                   help="the drone's camera: a drone's calibration (calibration/<drone>/camera_intrinsics.json), a "
                        "calibration file, or 'sim' (the stack's sim pinhole, Gazebo's)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fit", help="time the spline for the model, fly it, check it, plot it")
    trajectory_arguments(p)
    p.add_argument("--out", default="/tmp/quad8", help="the directory for flight.npz, summary.txt, fit.png")
    p.add_argument("--tilt-max", type=float, default=timing.Limits.tilt_max_deg, help="deg")
    p.add_argument("--cam-tilt", type=float, default=None,
                   help="deg, up: the camera's tilt on its mount (default: the calibration file's; Gollum's -2.2)")
    p.set_defaults(fn=cmd_fit)
    w = sub.add_parser("sweep", help="the time against the tilt limit, and the gates in the picture against the camera's tilt")
    trajectory_arguments(w)
    w.add_argument("--out", default="/tmp/quad8_sweep", help="the directory for sweep.txt, sweep.png")
    w.add_argument("--tilt", default="30,40,45,50,55,60", help="deg: the tilt limits, comma-separated")
    w.add_argument("--cam-tilt", default="file,10,15,20,25,30,40",
                   help="deg, up: the camera tilts, comma-separated ('file': the calibration file's)")
    w.add_argument("--fly", action="store_true", help="fly each one, and judge the camera on the flown attitude")
    w.add_argument("--jobs", type=int, default=0, help="processes (default: one per run, up to the CPUs)")
    w.set_defaults(fn=cmd_sweep)
    g = sub.add_parser("gazebo", help="the flight in Gazebo: the course world, a chase camera, a recording")
    g.add_argument("flight", help="flight.npz from `fit`")
    import gz_show
    gz_show.arguments(g)
    g.set_defaults(fn=gz_show.run)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
