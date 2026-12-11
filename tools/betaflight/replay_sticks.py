#!/usr/bin/env python3
"""A recorded flight's sticks into the real Betaflight (SITL) and into the hand-written FC, and both
attitude responses against what the drone's own FC reported in that flight.

    python3 -s tools/betaflight/replay_sticks.py gollum/0185_auto --sitl-fly ~/bf_sitl/sitl_fly \\
        --bundle B.json --sitl ~/betaflight-4.4.3/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum --out DIR
    python3 -s tools/betaflight/replay_sticks.py gollum/0185_auto --lockstep --sitl-fly ~/bf_sitl/lockstep_fly \\
        --sitl ~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum_lockstep --out DIR \\
        [--plant tools/ros2/plant/gollum_plant.yaml]

The run's csv/cmd.csv holds the sticks the stack streamed (roll, pitch, yaw, throttle) at its
control rate; the rows with the override engaged (the Jetson flying) from TAKEOFF to the end of
COURSE are the replay. tools/betaflight/sitl_fly.cpp (built beside the SITL) flies them open loop on
the simulator's quadcopter, twice in one go: through the SITL (Betaflight's own MSP_ATTITUDE is
recorded) and through QuadPlant's hand-written FC. Open loop the position drifts -- nothing closes
it -- but in ANGLE mode the attitude follows the sticks through the FC and the airframe, which is
what is compared: each against csv/fc_attitude.csv, the drone FC's MSP_ATTITUDE in that flight.

--lockstep: the first-principles plant (native/sim/plant.hpp) under the lockstep Betaflight
(tools/betaflight/lockstep_fly.cpp; build_sitl.sh --lockstep, sitl_setup.py --lockstep) instead,
at the drone's 8 kHz gyro and 4 kHz PID, as fast as it goes; there is no hand-written FC there. Its
pack starts at the run's own resting voltage (cell_v_rest: the FC's reading before the arm).

Reported per axis (roll, pitch): RMS and p90 of the difference, the correlation, and the lag that
best aligns the two (cross-correlation, +: the simulated response is late). It writes
replay_sticks.csv (the sticks), sitl_fly.csv (sitl_fly's output) and replay_compare.txt in --out.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T_PRE = 7.0          # sitl_fly.cpp: boot, valid RX, arm and spool before the replay's first row


def flightlogs_root():
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import localcfg  # noqa: E402
    return localcfg.flightlogs()


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def window(cmd):
    """The rows the Jetson flew (override on) from TAKEOFF to the end of COURSE."""
    rows = [r for r in cmd if r["override"] == "1" and r["phase"] in ("TAKEOFF", "HOVER", "COURSE")]
    if not rows:
        raise SystemExit("replay_sticks: no override rows in TAKEOFF..COURSE")
    return rows


def cell_v_rest(run, plant=None, cells=6):
    """The run's pack at rest before the arm, per cell: the FC's voltage (csv/fc_battery.csv) over the
    span before the arm, plus the avionics' load through both branches (the plant file's pack_r0_ohm +
    pack_r1_ohm; PlantParams' defaults without one). lockstep_fly --cell-v-rest, so a replay's pack
    starts where the run's did."""
    r = {"pack_r0_ohm": 0.061, "pack_r1_ohm": 0.035}
    if plant:
        for line in open(os.path.expanduser(plant)):
            k = line.split(":", 1)[0].strip()
            if k in r:
                r[k] = float(line.split(":", 1)[1].split("#")[0])
    r_ohm = r["pack_r0_ohm"] + r["pack_r1_ohm"]
    est = read_csv(os.path.join(run, "csv", "est.csv"))
    t_arm = float(next(x["t_mono_s"] for x in est if x["armed"] == "1"))
    pre = [x for x in read_csv(os.path.join(run, "csv", "fc_battery.csv")) if float(x["t_mono_s"]) < t_arm - 0.5]
    if not pre:
        raise SystemExit("replay_sticks: no battery reading before the arm in %s" % run)
    v = np.mean([float(x["voltage_v"]) for x in pre])
    i = np.mean([float(x["amps"]) for x in pre])
    return (v + i * r_ohm) / cells


def align(t, a, b, max_lag_s=0.3, dt=0.01):
    """The lag (s) that best aligns b to a (b late: +) and the correlation there."""
    best = (0.0, -2.0)
    for k in range(-int(max_lag_s / dt), int(max_lag_s / dt) + 1):
        bb = np.interp(t, t + k * dt, b)
        c = np.corrcoef(a, bb)[0, 1]
        if c > best[1]:
            best = (k * dt, c)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="the recorded run, relative to the flight logs root (e.g. gollum/0185_auto) or a path")
    ap.add_argument("--sitl-fly", required=True, help="sitl_fly, built from tools/betaflight/sitl_fly.cpp")
    ap.add_argument("--bundle", help="a bundle for the run's drone (tools/ros2/bundle.py --drone ...); not with --lockstep")
    ap.add_argument("--lockstep", action="store_true",
                    help="--sitl-fly is lockstep_fly, --sitl the lockstep build: the first-principles plant, no hand-written FC")
    ap.add_argument("--sitl", required=True, help="betaflight_SITL.elf (tools/betaflight/build_sitl.sh)")
    ap.add_argument("--work", required=True, help="the SITL's configured directory (tools/betaflight/sitl_setup.py)")
    ap.add_argument("--out", required=True, help="where the replay's files go")
    ap.add_argument("--plant", help="with --lockstep: a plant file (tools/ros2/plant/gollum_plant.yaml) over the nominal parameters")
    ap.add_argument("--fly-arg", action="append", default=[],
                    help="one more option for sitl_fly / lockstep_fly, as --fly-arg=--crsf-hz=50 (repeatable)")
    ap.add_argument("--start-alt-m", type=float, default=1000.0,
                    help="both plants start the replay this high (sitl_fly --start-alt-m), so open-loop drift in "
                         "height never puts either on the floor, where it is held level (default 1000)")
    a = ap.parse_args()
    run = a.run if os.path.isdir(a.run) else os.path.join(flightlogs_root(), a.run)
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)

    rows = window(read_csv(os.path.join(run, "csv", "cmd.csv")))
    t0 = float(rows[0]["t_mono_s"])
    sticks = os.path.join(out, "replay_sticks.csv")
    with open(sticks, "w") as f:
        f.write("t,roll,pitch,yaw,throttle\n")
        for r in rows:
            f.write("%.4f,%s,%s,%s,%s\n" % (float(r["t_mono_s"]) - t0, r["stick_r"], r["stick_p"], r["stick_y"], r["throttle"]))
    print("replay_sticks: %d rows, %.1f s from %s's %s (t %.2f)" % (len(rows), float(rows[-1]["t_mono_s"]) - t0,
                                                                 os.path.basename(run), rows[0]["phase"], t0))

    # the SITL in its configured directory, then sitl_fly against it
    sitl = subprocess.Popen([os.path.expanduser(a.sitl)], cwd=os.path.expanduser(a.work),
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        time.sleep(1.5)
        fly_csv = os.path.join(out, "sitl_fly.csv")
        cmd = [os.path.expanduser(a.sitl_fly), "--replay", sticks, "--out", fly_csv, "--start-alt-m", str(a.start_alt_m)]
        for x in a.fly_arg:
            cmd += x.split("=", 1)
        if a.plant:
            if not a.lockstep:
                raise SystemExit("replay_sticks: --plant is lockstep_fly's (--lockstep)")
            cmd += ["--plant", os.path.abspath(os.path.expanduser(a.plant))]
        if a.lockstep and not any(x.startswith("--cell-v-rest") for x in a.fly_arg):
            cmd += ["--cell-v-rest", "%.4f" % cell_v_rest(run, a.plant)]
        if not a.lockstep:
            if not a.bundle:
                raise SystemExit("replay_sticks: --bundle (or --lockstep)")
            cmd += ["--bundle", os.path.expanduser(a.bundle)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit("replay_sticks: sitl_fly failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    finally:
        sitl.kill()
        sitl.wait()

    sim = read_csv(fly_csv)
    ts = np.array([float(x["t"]) - T_PRE for x in sim])
    keep = ts >= 0.0
    ts = ts[keep]
    col = lambda k: np.array([float(x[k]) for x in sim])[keep]  # noqa: E731
    armed = col("armed")
    if not armed.any():
        raise SystemExit("replay_sticks: Betaflight never armed in the replay (sitl_fly.csv)")
    # the drone's FC, on the replay's clock; MSP_ATTITUDE: roll right +, pitch nose-down +
    att = read_csv(os.path.join(run, "csv", "fc_attitude.csv"))
    ta = np.array([float(x["t_mono_s"]) for x in att]) - t0
    rec = {"roll": np.array([float(x["roll_deg"]) for x in att]), "pitch": np.array([float(x["pitch_deg"]) for x in att])}
    end = min(ts[-1], ta[-1])
    t = np.arange(0.0, end, 0.01)
    lines = ["replay of %s: %.1f s of the Jetson's sticks (TAKEOFF..COURSE), open loop" % (os.path.basename(run), end),
             "the drone FC's MSP_ATTITUDE against: " + ("the lockstep Betaflight on the first-principles plant (its own MSP_ATTITUDE)"
                                                        if a.lockstep else "Betaflight SITL (its own MSP_ATTITUDE) and the hand-written FC (the model's truth)"),
             "%-6s %-22s %8s %8s %8s %8s" % ("axis", "against", "rms deg", "p90 deg", "corr", "lag s")]
    for axis in ("roll", "pitch"):
        r_ = np.interp(t, ta, rec[axis])
        bf = np.interp(t, ts, col("bf_" + axis))                       # MSP: same convention as the record
        against = [("Betaflight lockstep" if a.lockstep else "Betaflight SITL", bf)]
        if not a.lockstep:
            m = np.interp(t, ts, col("m_" + axis) * (1.0 if axis == "roll" else -1.0))   # truth (pitch nose-up +) to MSP's
            against.append(("hand-written FC", m))
        for name, x in against:
            d = x - r_
            lag, c = align(t, r_, x)
            lines.append("%-6s %-22s %8.2f %8.2f %8.3f %+8.2f" % (axis, name, np.sqrt(np.mean(d * d)), np.percentile(np.abs(d), 90), c, lag))
    if a.lockstep:
        lines.append("airborne (clear of the floor) for %.0f %% of the replay" % (100.0 * np.mean(col("z") > 0.1)))
    else:
        lines.append("airborne (clear of the floor) for: Betaflight's plant %.0f %%, the hand-written FC's %.0f %% of the replay" % (
            100.0 * np.mean(col("z") > 0.1), 100.0 * np.mean(col("m_z") > 0.1)))
    lines.append("recorded attitude range: roll %.1f..%.1f deg, pitch %.1f..%.1f deg" % (
        rec["roll"].min(), rec["roll"].max(), rec["pitch"].min(), rec["pitch"].max()))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(out, "replay_compare.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
