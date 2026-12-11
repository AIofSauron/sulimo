#!/usr/bin/env python3
"""Postdiction 1 of docs/architecture/simulator.md §7.3: the FC's level walk at acc_lpf_hz 100. From the
logs of runs that hovered at 100 Hz, and from the same runs' sticks through the lockstep Betaflight and
the plant at each vibration amplitude.

    python3 -s tools/sysid/score_walk.py gollum/0154_auto gollum/0159_auto --lockstep-fly ~/bf_sitl/lockstep_fly \\
        --sitl ~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum_lockstep_0919 \\
        --plant tools/ros2/plant/gollum_plant.yaml --amplitudes 0,2,4,8 --out DIR

The walk is the FC's attitude less the attitude's truth, roll and pitch, from the start of TAKEOFF.
In the logs the truth is the gyro integrated from the pad (MSP_RAW_IMU, its rest bias removed, started
from the FC's attitude before the arm): the PQ1 repo's tools/postflight_check.py, the measure of
FIELD_TRAPS.md §11. The ESKF is no reference here: it fused the FC's level (sigma 2 deg then), so the
FC less the ESKF (fit_vibration's measure) hides most of a walk. The gyro integral drifts too (about
0.1-0.3 deg over 20 s), so it is a reference for degrees, not tenths. In the simulator the truth is the
plant's attitude, on the run's sticks open loop (replay_sticks.py's window, TAKEOFF..COURSE), with
lockstep_fly --vib-acc-1x A/2,A/2,A as fit_vibration flies it, once per amplitude A and seed, and
each --vib X,Y,Z as given (score_imu.py --fit's per axis).
Reported at the end of HOVER (a +-0.25 s mean) and as the largest over TAKEOFF..HOVER. Writes
walk.txt in --out.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "betaflight"))
import replay_sticks  # noqa: E402

T_PRE = replay_sticks.T_PRE
GYRO_COUNTS_PER_DPS = 16.4


def qmul(q, r):
    w, x, y, z = q
    a, b, c, d = r
    return np.array([w*a - x*b - y*c - z*d, w*b + x*a + y*d - z*c, w*c - x*d + y*a + z*b, w*d + x*c - y*b + z*a])


def gyro_attitude(t, g_counts, roll0_deg, pitch0_deg, t_arm):
    """(t, roll, pitch) deg from the gyro alone from 0.5 s before the arm, FRD, pitch nose-up +;
    roll0 and pitch0 (nose-up +) the FC's attitude there."""
    g = np.radians(g_counts / GYRO_COUNTS_PER_DPS) * np.array([1.0, -1.0, -1.0])
    rest = (t > t[0] + 1.0) & (t < t_arm - 0.5)
    if rest.sum() < 50:
        raise SystemExit("score_walk: no rest span before the arm to take the gyro bias from")
    g = g - g[rest].mean(0)
    k0 = int(np.flatnonzero(t >= t_arm - 0.5)[0])
    ro, pi = np.radians(roll0_deg), np.radians(pitch0_deg)
    q = np.array([np.cos(ro/2)*np.cos(pi/2), np.sin(ro/2)*np.cos(pi/2), np.cos(ro/2)*np.sin(pi/2), -np.sin(ro/2)*np.sin(pi/2)])
    out = np.empty((len(t) - k0 - 1, 3))
    for n, k in enumerate(range(k0 + 1, len(t))):
        w = g[k] * min(max(t[k] - t[k-1], 0.0), 0.1)
        th = np.linalg.norm(w)
        if th > 1e-12:
            q = qmul(q, np.r_[np.cos(th/2), np.sin(th/2) * w / th])
            q /= np.linalg.norm(q)
        w_, x, y, z = q
        out[n] = (t[k], np.degrees(np.arctan2(2*(w_*x + y*z), 1 - 2*(x*x + y*y))),
                  np.degrees(np.arcsin(np.clip(2*(w_*y - z*x), -1, 1))))
    return out


def walk(tq, t, fc_r, fc_p, t_ref, ref_r, ref_p, t0):
    """FC less the reference at the times tq (+-0.25 s means), less the same at t0: (roll, pitch)."""
    def at(tt):
        w = np.linspace(tt - 0.25, tt + 0.25, 11)
        return (np.mean(np.interp(w, t, fc_r) - np.interp(w, t_ref, ref_r)),
                np.mean(np.interp(w, t, fc_p) - np.interp(w, t_ref, ref_p)))
    r0, p0 = at(t0)
    v = np.array([at(tt) for tt in tq])
    return v[:, 0] - r0, v[:, 1] - p0


def summary(tq, wr, wp):
    """the walk at the end of HOVER (tq's last) and its largest, roll / pitch"""
    big = lambda x: x[np.argmax(np.abs(x))]  # noqa: E731
    return "end %+5.1f / %+5.1f   largest %+5.1f / %+5.1f" % (wr[-1], wp[-1], big(wr), big(wp))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="runs relative to the flight logs root (e.g. gollum/0159_auto) or paths")
    ap.add_argument("--lockstep-fly", required=True, help="lockstep_fly (tools/betaflight/lockstep_fly.cpp)")
    ap.add_argument("--sitl", required=True, help="the lockstep build's betaflight_SITL.elf (build_sitl.sh --lockstep)")
    ap.add_argument("--work", required=True, help="the SITL's directory, set up from the runs' own dump (sitl_setup.py --lockstep)")
    ap.add_argument("--plant", help="a plant file (tools/ros2/plant/gollum_plant.yaml)")
    ap.add_argument("--amplitudes", default="0,2,4,8", help="the imbalance family's amplitudes, m/s^2 at the hover's rotor speed")
    ap.add_argument("--vib", action="append", default=[], help="a vibration per axis, X,Y,Z m/s^2, flown as well (repeatable)")
    ap.add_argument("--seeds", default="1", help="lockstep_fly --seed values (the vibration's phases)")
    ap.add_argument("--stick-delay-s", type=float, default=0.032, help="as score_horizon.py: the stack's measured delay")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    lines = ["the FC's level walk from TAKEOFF, roll / pitch deg (nose-up +): the logs' FC less the gyro, the simulator's "
             "Betaflight less the truth; plant %s" % (a.plant or "nominal")]
    for name in a.runs:
        run = name if os.path.isdir(name) else os.path.join(replay_sticks.flightlogs_root(), name)
        rd = lambda f: replay_sticks.read_csv(os.path.join(run, "csv", f))  # noqa: E731
        col = lambda L, k: np.array([float(x[k]) for x in L])  # noqa: E731
        cmd = rd("cmd.csv")
        rows = replay_sticks.window(cmd)
        t0 = float(rows[0]["t_mono_s"])
        hover = [float(r["t_mono_s"]) - t0 for r in rows if r["phase"] == "HOVER"]
        if not hover:
            lines.append("%s: no HOVER, left out" % os.path.basename(run))
            continue
        tq = np.arange(0.0, hover[-1], 0.5)
        tq = np.r_[tq, hover[-1]]

        # the logs: MSP_ATTITUDE (pitch nose-down +) against the gyro's integral (nose-up +)
        est = rd("est.csv")
        t_arm = float(next(x["t_mono_s"] for x in est if x["armed"] == "1")) - t0
        imu = rd("fc_imu.csv")
        ti = col(imu, "t_mono_s") - t0
        att = rd("fc_attitude.csv")
        ta = col(att, "t_mono_s") - t0
        fr, fp = col(att, "roll_deg"), -col(att, "pitch_deg")
        k = int(np.searchsorted(ta, t_arm - 0.5))
        gy = gyro_attitude(ti, np.c_[col(imu, "gx"), col(imu, "gy"), col(imu, "gz")], fr[k], fp[k], t_arm)
        wr, wp = walk(tq, ta, fr, fp, gy[:, 0], gy[:, 1], gy[:, 2], 0.0)
        lines.append("%s (HOVER ends %.0f s after TAKEOFF)" % (os.path.basename(run), hover[-1]))
        lines.append("  the logs             %s" % summary(tq, wr, wp))

        sticks = os.path.join(out, "sticks_%s.csv" % os.path.basename(run))
        with open(sticks, "w") as f:
            f.write("t,roll,pitch,yaw,throttle\n")
            for r in rows:
                f.write("%.4f,%s,%s,%s,%s\n" % (float(r["t_mono_s"]) - t0, r["stick_r"], r["stick_p"], r["stick_y"], r["throttle"]))
        vibs = [("A %4.1f m/s^2" % A, (A / 2, A / 2, A)) for A in [float(x) for x in a.amplitudes.split(",") if x]]
        vibs += [("vib %s" % v, tuple(float(x) for x in v.split(","))) for v in a.vib]
        for label, vib in vibs:
            for seed in a.seeds.split(","):
                fly = os.path.join(out, "fly.csv")
                sitl = subprocess.Popen([os.path.expanduser(a.sitl)], cwd=os.path.expanduser(a.work),
                                        stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
                try:
                    time.sleep(1.5)
                    c = [os.path.expanduser(a.lockstep_fly), "--replay", sticks, "--out", fly, "--start-alt-m", "1000",
                         "--stick-delay-s", str(a.stick_delay_s), "--seed", seed, "--vib-acc-1x", "%g,%g,%g" % vib,
                         "--cell-v-rest", "%.4f" % replay_sticks.cell_v_rest(run, a.plant)]
                    if a.plant:
                        c += ["--plant", os.path.abspath(os.path.expanduser(a.plant))]
                    r = subprocess.run(c, capture_output=True, text=True)
                finally:
                    sitl.kill()
                    sitl.wait()
                if r.returncode != 0:
                    lines.append("  %s seed %s: lockstep_fly failed: %s" % (label, seed, (r.stdout + r.stderr)[-300:]))
                    continue
                s = [x for x in replay_sticks.read_csv(fly) if x["bf_roll"] not in ("", "nan")]
                ts = col(s, "t") - T_PRE
                sr, sp = col(s, "roll"), col(s, "pitch")
                br, bp = col(s, "bf_roll"), -col(s, "bf_pitch")
                swr, swp = walk(tq, ts, br, bp, ts, sr, sp, 0.0)
                lines.append("  %-13s seed %s %s" % (label, seed, summary(tq, swr, swp)))
                print(lines[-1], flush=True)
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "walk.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
