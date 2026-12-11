#!/usr/bin/env python3
"""Threshold I of docs/architecture/simulator.md §7.2: the short-horizon error. From logged states of
a held-out run, the run's own sticks through the lockstep Betaflight and the plant for 0.5, 1 and 2 s,
against what the drone did.

    python3 -s tools/sysid/score_horizon.py gollum/0185_auto --lockstep-fly ~/bf_sitl/lockstep_fly \\
        --sitl ~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum_lockstep \\
        --plant tools/ros2/plant/gollum_plant.yaml --stick-delay-s 0.032 --out DIR

One replay of the run (tools/betaflight/replay_sticks.py's window, TAKEOFF..COURSE, open loop), with
an anchor every --every s (longer than the longest horizon): there lockstep_fly --anchors sets the plant's velocity to the ESKF's
(csv/est.csv, turned into the plant's heading); the pack starts at the run's own resting voltage. Betaflight is not restarted, so its attitude
estimate, its integrators and the plant's attitude go on from the replay itself; the attitude is
scored as the change from the anchor (the simulator's change against the drone's, MSP_ATTITUDE both),
so a standing offset between the two does not count, which is what starting from the logged state
would give. An anchor whose window holds an upset the sticks did not command (the log's roll or
pitch past --upset-deg: a gate touched) is left out and named, and so is one whose window starts on the
pad (the ESKF's height under --pad-m: the replay flies from --start-alt-m, so a drone still on its legs
early in TAKEOFF is compared with a plant in the air). Scored at each horizon h, over the
anchors (roll and pitch pooled for the attitude):

  attitude     RMS of the change's error at t+h; skill 1 - RMS / RMS(holding the attitude)
  vertical v   RMS of the plant's v_d against the ESKF's at t+h; skill against holding the ESKF's v_d
  accel z      RMS over [t, t+h] of the accelerometer's z, both 0-10 Hz, as MSP_RAW_IMU reports it
               (the simulator's polled as the stack polls it, lockstep_fly --imu-out), in m/s^2 by
               each one's 1 g at rest

Pass at 1 s (§7.2): attitude RMS <= 1.0 deg and skill >= 0.5; v_d RMS <= 0.15 m/s and skill >= 0.3;
accel z RMS <= 0.5 m/s^2. Writes anchors.csv, fly.csv, imu.csv and horizon.txt in --out.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "betaflight"))
import replay_sticks  # noqa: E402

T_PRE = replay_sticks.T_PRE
G = 9.80665


def lowpass(x, fs, fc):
    """Zero-phase brick wall at fc (Hz) on a uniformly sampled series."""
    X = np.fft.rfft(x - x.mean())
    X[np.fft.rfftfreq(len(x), 1.0 / fs) > fc] = 0.0
    return np.fft.irfft(X, len(x)) + x.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="the held-out run, relative to the flight logs root (e.g. gollum/0185_auto) or a path")
    ap.add_argument("--lockstep-fly", required=True, help="lockstep_fly (tools/betaflight/lockstep_fly.cpp)")
    ap.add_argument("--sitl", required=True, help="the lockstep build's betaflight_SITL.elf (build_sitl.sh --lockstep)")
    ap.add_argument("--work", required=True, help="the SITL's directory (sitl_setup.py --lockstep)")
    ap.add_argument("--plant", help="a plant file (tools/ros2/plant/gollum_plant.yaml)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=float, default=2.5,
                    help="seconds between anchors, more than the longest horizon (the next anchor resets the plant)")
    ap.add_argument("--horizons", default="0.5,1,2")
    ap.add_argument("--start-alt-m", type=float, default=1000.0, help="as replay_sticks.py: never on the floor")
    ap.add_argument("--stick-delay-s", type=float, default=0.0,
                    help="lockstep_fly --stick-delay-s: when the FC had each command (tools/sysid/fit_stick_delay.py; 0185: 0.032)")
    ap.add_argument("--pad-m", type=float, default=0.2,
                    help="an anchor whose window starts below this height (the ESKF's, from the pad) is left out: on the pad")
    ap.add_argument("--upset-deg", type=float, default=25.0,
                    help="an anchor whose longest horizon holds a logged roll or pitch past this is left out and named: "
                         "an upset the sticks did not command (0185 at 87 s: 47 deg of roll on no roll stick, near gate 9)")
    a = ap.parse_args()
    run = a.run if os.path.isdir(a.run) else os.path.join(replay_sticks.flightlogs_root(), a.run)
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    horizons = [float(h) for h in a.horizons.split(",")]
    if a.every <= max(horizons):
        raise SystemExit("score_horizon: --every must exceed the longest horizon (the next anchor resets the plant)")
    rd = lambda name: replay_sticks.read_csv(os.path.join(run, "csv", name))  # noqa: E731

    rows = replay_sticks.window(rd("cmd.csv"))
    t0 = float(rows[0]["t_mono_s"])
    sticks = os.path.join(out, "sticks.csv")
    with open(sticks, "w") as f:
        f.write("t,roll,pitch,yaw,throttle\n")
        for r in rows:
            f.write("%.4f,%s,%s,%s,%s\n" % (float(r["t_mono_s"]) - t0, r["stick_r"], r["stick_p"], r["stick_y"], r["throttle"]))
    end = float(rows[-1]["t_mono_s"]) - t0
    tc = np.array([float(r["t_mono_s"]) for r in rows]) - t0
    phase_of = lambda t: rows[max(0, np.searchsorted(tc, t) - 1)]["phase"]  # noqa: E731

    est = rd("est.csv")
    te = np.array([float(r["t_mono_s"]) for r in est]) - t0
    ev = {k: np.array([float(r[k]) for r in est]) for k in ("vx", "vy", "vz")}
    z_up = -np.array([float(r["pz"]) for r in est])
    yaw = np.unwrap(np.radians([float(r["yaw_deg"]) for r in est]))
    tk = np.arange(1.0, end - max(horizons), a.every)
    with open(os.path.join(out, "anchors.csv"), "w") as f:
        f.write("t,vn,ve,vd,yaw_deg\n")
        for t in tk:
            f.write("%.4f,%.4f,%.4f,%.4f,%.3f\n" % (t, np.interp(t, te, ev["vx"]), np.interp(t, te, ev["vy"]),
                                                    np.interp(t, te, ev["vz"]), np.degrees(np.interp(t, te, yaw))))

    sitl = subprocess.Popen([os.path.expanduser(a.sitl)], cwd=os.path.expanduser(a.work),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        time.sleep(1.5)
        cmd = [os.path.expanduser(a.lockstep_fly), "--replay", sticks, "--anchors", os.path.join(out, "anchors.csv"),
               "--out", os.path.join(out, "fly.csv"), "--imu-out", os.path.join(out, "imu.csv"),
               "--start-alt-m", str(a.start_alt_m), "--stick-delay-s", str(a.stick_delay_s),
               "--cell-v-rest", "%.4f" % replay_sticks.cell_v_rest(run, a.plant)]
        if a.plant:
            cmd += ["--plant", os.path.abspath(os.path.expanduser(a.plant))]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("score_horizon: lockstep_fly failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    finally:
        sitl.kill()
        sitl.wait()

    sim = replay_sticks.read_csv(os.path.join(out, "fly.csv"))
    ts = np.array([float(x["t"]) for x in sim]) - T_PRE
    scol = lambda k: np.array([float(x[k]) for x in sim])  # noqa: E731
    att = rd("fc_attitude.csv")
    ta = np.array([float(x["t_mono_s"]) for x in att]) - t0
    real_att = {k: np.array([float(x[k + "_deg"]) for x in att]) for k in ("roll", "pitch")}
    sim_att = {k: scol("bf_" + k) for k in ("roll", "pitch")}
    sim_vd = scol("vd")

    # the accelerometers at 200 Hz, each in m/s^2 by its own 1 g at rest (before arming)
    fs = 200.0
    imu = [x for x in replay_sticks.read_csv(os.path.join(out, "imu.csv")) if x["stream"] == "imu"]
    ti_s = np.array([float(x["t"]) for x in imu]) - T_PRE
    az_s = np.array([float(x["v2"]) for x in imu])
    g_s = np.median(az_s[ti_s < -2.0])
    raw = rd("fc_imu.csv")
    ti_r = np.array([float(x["t_mono_s"]) for x in raw]) - t0
    az_r = np.array([float(x["az"]) for x in raw])
    g_r = np.median(az_r[ti_r < -3.0])
    tg = np.arange(0.0, end, 1.0 / fs)
    acc_s = lowpass(np.interp(tg, ti_s, az_s) * G / g_s, fs, 10.0)
    acc_r = lowpass(np.interp(tg, ti_r, az_r) * G / g_r, fs, 10.0)

    pad = [t for t in tk if z_up[(te >= t) & (te <= t + max(horizons))].min(initial=np.inf) < a.pad_m]
    upset = [t for t in tk if any(np.abs(real_att[k][(ta >= t) & (ta <= t + max(horizons))]).max(initial=0.0) > a.upset_deg
                                  for k in ("roll", "pitch"))]
    lines = ["short-horizon error of %s: %d anchors every %.1f s over %.1f s (TAKEOFF..COURSE), plant %s" % (
                 os.path.basename(run), len(tk) - len(set(upset) | set(pad)), a.every, end, a.plant or "nominal"),
             "left out, the log past %.0f deg (an upset the sticks did not command): %s" % (
                 a.upset_deg, ", ".join("%.0f s" % t for t in upset) or "none"),
             "left out, on the pad (under %.2f m): %s" % (a.pad_m, ", ".join("%.1f s" % t for t in pad) or "none"),
             "1 g at rest: the drone's %.1f counts, the simulator's %.1f" % (g_r, g_s),
             "%-5s %-7s %9s %9s %7s %9s %9s %7s %9s" % ("h s", "phase", "att deg", "hold deg", "skill", "vd m/s", "hold m/s",
                                                        "skill", "az m/s2")]
    verdict = {}
    for h in horizons:
        for phase in ("all", "COURSE"):
            keep = [t for t in tk if t not in upset and t not in pad and (phase == "all" or phase_of(t) == phase)]
            if not keep:
                continue
            e_att, e_hold, e_vd, e_vh, e_az = [], [], [], [], []
            for t in keep:
                for k in ("roll", "pitch"):
                    d_real = np.interp(t + h, ta, real_att[k]) - np.interp(t, ta, real_att[k])
                    d_sim = np.interp(t + h, ts, sim_att[k]) - np.interp(t, ts, sim_att[k])
                    e_att.append(d_sim - d_real)
                    e_hold.append(d_real)
                vd_real = np.interp(t + h, te, ev["vz"])
                e_vd.append(np.interp(t + h, ts, sim_vd) - vd_real)
                e_vh.append(np.interp(t, te, ev["vz"]) - vd_real)
                w = (tg >= t) & (tg < t + h)
                e_az.extend(acc_s[w] - acc_r[w])
            rms = lambda x: float(np.sqrt(np.mean(np.square(x))))  # noqa: E731
            att_rms, hold_rms, vd_rms, vh_rms, az_rms = rms(e_att), rms(e_hold), rms(e_vd), rms(e_vh), rms(e_az)
            att_skill, vd_skill = 1.0 - att_rms / hold_rms, 1.0 - vd_rms / vh_rms
            lines.append("%-5.1f %-7s %9.3f %9.3f %7.2f %9.3f %9.3f %7.2f %9.3f" % (
                h, phase, att_rms, hold_rms, att_skill, vd_rms, vh_rms, vd_skill, az_rms))
            if h == 1.0 and phase == "all":
                verdict = {"attitude RMS <= 1.0 deg": att_rms <= 1.0, "attitude skill >= 0.5": att_skill >= 0.5,
                           "v_d RMS <= 0.15 m/s": vd_rms <= 0.15, "v_d skill >= 0.3": vd_skill >= 0.3,
                           "accel z RMS <= 0.5 m/s^2": az_rms <= 0.5}
    if verdict:
        lines.append("threshold I at 1 s: " + "; ".join("%s %s" % (k, "pass" if v else "FAIL") for k, v in verdict.items()))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "horizon.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
