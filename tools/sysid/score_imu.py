#!/usr/bin/env python3
"""Threshold E of docs/architecture/simulator.md §7.2: the IMU as MSP reports it, in HOVER, the drone's
against the lockstep Betaflight's on the same sticks; and, with --fit, the vibration's amplitude per axis.

    python3 -s tools/sysid/score_imu.py gollum/0185_auto --lockstep-fly ~/bf_sitl/lockstep_fly \\
        --sitl ~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum_lockstep \\
        --plant tools/ros2/plant/gollum_plant.yaml [--vib 0,0,0 --vib 4,4,8] [--fit 4,4,8] --out DIR

The drone's side is csv/fc_imu.csv (MSP_RAW_IMU as the stack polled it); the simulator's lockstep_fly
--imu-out, polled as the stack polls. Each is put on a 200 Hz grid over the run's HOVER (its first 0.5 s
left out), its line taken out, and its RMS reported in threshold E's bands, 1-10, 10-30 and 30-95 Hz,
per axis: accelerometer x, y, z (counts, 512 = 1 g) and gyro x, y, z (counts, 16.4 = 1 deg/s). E passes
when sim / real is in [0.8, 1.25] for every band and axis. Each --vib flies lockstep_fly --vib-acc-1x
X,Y,Z (m/s^2 at the hover's rotor speed); without one, the plant file's own.

--fit X,Y,Z flies the sticks at no vibration and at X,Y,Z, and per axis scales the amplitude to the
drone's: the vibration adds to the motion in quadrature, so A = A_test sqrt((real^2 - none^2) /
(test^2 - none^2)) over 1-95 Hz, the runs' mean squares pooled. It is only meaningful through a filter
that lets the vibration through (acc_lpf_hz 100); at 10 Hz the motion dominates and an axis whose drone
reads under the simulator's no-vibration motion is reported as 0. Writes imu.txt in --out.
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
FS = 200.0
BANDS = ((1.0, 10.0), (10.0, 30.0), (30.0, 95.0))
AXES = ("acc x", "acc y", "acc z", "gyro x", "gyro y", "gyro z")


def band_rms(t, x, t0, t1):
    """RMS of x in each of BANDS and over 1-95 Hz, on a FS grid over [t0, t1], its line taken out (Hann)"""
    g = np.arange(t0, t1, 1.0 / FS)
    y = np.interp(g, t, x)
    y = y - np.polyval(np.polyfit(g - g[0], y, 1), g - g[0])
    w = np.hanning(len(y))
    p = np.abs(np.fft.rfft(y * w)) ** 2 * 2.0 / (len(y) ** 2 * np.mean(w * w))
    f = np.fft.rfftfreq(len(y), 1.0 / FS)
    return [float(np.sqrt(p[(f >= lo) & (f < hi)].sum())) for lo, hi in BANDS + ((1.0, 95.0),)]


def fly(a, run, sticks, vib, out):
    """lockstep_fly on the sticks; vib None: the plant file's. The --imu-out rows (t on the sticks' clock)"""
    imu = os.path.join(out, "imu_out.csv")
    sitl = subprocess.Popen([os.path.expanduser(a.sitl)], cwd=os.path.expanduser(a.work),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        time.sleep(1.5)
        c = [os.path.expanduser(a.lockstep_fly), "--replay", sticks, "--out", os.path.join(out, "fly.csv"),
             "--imu-out", imu, "--start-alt-m", "1000", "--stick-delay-s", str(a.stick_delay_s),
             "--cell-v-rest", "%.4f" % replay_sticks.cell_v_rest(run, a.plant)]
        if vib is not None:
            c += ["--vib-acc-1x", "%g,%g,%g" % tuple(vib)]
        if a.plant:
            c += ["--plant", os.path.abspath(os.path.expanduser(a.plant))]
        r = subprocess.run(c, capture_output=True, text=True)
    finally:
        sitl.kill()
        sitl.wait()
    if r.returncode != 0:
        raise SystemExit("score_imu: lockstep_fly failed: " + (r.stdout + r.stderr)[-500:])
    s = [x for x in replay_sticks.read_csv(imu) if x["stream"] == "imu"]
    return np.array([float(x["t"]) for x in s]) - T_PRE, np.array([[float(x["v%d" % k]) for k in range(6)] for x in s])


def vec(s):
    v = [float(x) for x in s.split(",")]
    if len(v) != 3:
        raise SystemExit("score_imu: a vibration is X,Y,Z")
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="+", help="runs relative to the flight logs root (e.g. gollum/0185_auto) or paths")
    ap.add_argument("--lockstep-fly", required=True, help="lockstep_fly (tools/betaflight/lockstep_fly.cpp)")
    ap.add_argument("--sitl", required=True, help="the lockstep build's betaflight_SITL.elf (build_sitl.sh --lockstep)")
    ap.add_argument("--work", required=True, help="the SITL's directory, set up from the runs' own dump (sitl_setup.py --lockstep)")
    ap.add_argument("--plant", help="a plant file (tools/ros2/plant/gollum_plant.yaml)")
    ap.add_argument("--vib", action="append", default=[], help="a vibration to score, X,Y,Z m/s^2 (repeatable; default the plant file's)")
    ap.add_argument("--fit", help="X,Y,Z: fit the amplitude per axis from this one and none")
    ap.add_argument("--stick-delay-s", type=float, default=0.032, help="as score_horizon.py: the stack's measured delay")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    cases = [("the plant file's", None)] if not a.vib and not a.fit else []
    cases += [("vib %s" % v, vec(v)) for v in a.vib]
    if a.fit:
        cases += [("vib 0,0,0", [0.0, 0.0, 0.0]), ("vib %s" % a.fit, vec(a.fit))]
    lines = ["the IMU as MSP reports it in HOVER, RMS counts in %s Hz (and 1-95); plant %s" % (
        ", ".join("%g-%g" % b for b in BANDS), a.plant or "nominal")]
    pooled = {}   # case -> per axis, the runs' 1-95 Hz mean squares
    for name in a.runs:
        run = name if os.path.isdir(name) else os.path.join(replay_sticks.flightlogs_root(), name)
        rows = replay_sticks.window(replay_sticks.read_csv(os.path.join(run, "csv", "cmd.csv")))
        t0 = float(rows[0]["t_mono_s"])
        hover = [float(r["t_mono_s"]) - t0 for r in rows if r["phase"] == "HOVER"]
        if not hover or hover[-1] - hover[0] < 1.5:
            lines.append("%s: no HOVER of 1.5 s, left out" % os.path.basename(run))
            continue
        h0, h1 = hover[0] + 0.5, hover[-1]
        sticks = os.path.join(out, "sticks_%s.csv" % os.path.basename(run))
        with open(sticks, "w") as f:
            f.write("t,roll,pitch,yaw,throttle\n")
            for r in rows:
                f.write("%.4f,%s,%s,%s,%s\n" % (float(r["t_mono_s"]) - t0, r["stick_r"], r["stick_p"], r["stick_y"], r["throttle"]))
        imu = replay_sticks.read_csv(os.path.join(run, "csv", "fc_imu.csv"))
        ti = np.array([float(x["t_mono_s"]) for x in imu]) - t0
        xi = np.array([[float(x[k]) for k in ("ax", "ay", "az", "gx", "gy", "gz")] for x in imu])
        real = [band_rms(ti, xi[:, k], h0, h1) for k in range(6)]
        n0 = len(lines)
        lines.append("%s: HOVER %.1f s" % (os.path.basename(run), h1 - h0))
        lines.append("  %-7s %-24s" % ("axis", "drone") + "".join("  %-26s" % c for c, _ in cases))
        sims = [(c, [band_rms(ts, xs[:, k], h0, h1) for k in range(6)]) for c, v in cases
                for ts, xs in [fly(a, run, sticks, v, out)]]
        for k in range(6):
            row = "  %-7s %s" % (AXES[k], " ".join("%5.1f" % x for x in real[k][:3]) + " (%5.1f)" % real[k][3])
            for c, s in sims:
                row += "  " + " ".join("%4.2f" % (s[k][b] / real[k][b]) if real[k][b] > 0 else "  - " for b in range(3)) + \
                       " (%5.1f)  " % s[k][3]
            lines.append(row)
        for c, s in sims:
            ok = all(0.8 <= s[k][b] / real[k][b] <= 1.25 for k in range(6) for b in range(3) if real[k][b] > 0)
            lines.append("  threshold E, %s: %s" % (c, "pass" if ok else "FAIL"))
            pooled.setdefault(c, []).append([s[k][3] ** 2 for k in range(3)])
        pooled.setdefault("drone", []).append([real[k][3] ** 2 for k in range(3)])
        print("\n".join(lines[n0:]), flush=True)
    if a.fit and "drone" in pooled:
        m = {c: np.mean(np.array(v), axis=0) for c, v in pooled.items()}
        test, none = m["vib %s" % a.fit], m["vib 0,0,0"]
        fit = [vec(a.fit)[k] * np.sqrt(max(m["drone"][k] - none[k], 0.0) / max(test[k] - none[k], 1e-9)) for k in range(3)]
        lines.append("fit over %d runs (1-95 Hz, pooled): RMS counts drone %s, none %s, at %s %s" % (
            len(pooled["drone"]), "/".join("%.1f" % np.sqrt(x) for x in m["drone"]),
            "/".join("%.1f" % np.sqrt(x) for x in none), a.fit, "/".join("%.1f" % np.sqrt(x) for x in test)))
        lines.append("score_imu: vibration %.1f, %.1f, %.1f m/s^2 (x, y, z)" % tuple(fit))
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(out, "imu.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
