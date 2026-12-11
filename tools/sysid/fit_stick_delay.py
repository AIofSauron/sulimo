#!/usr/bin/env python3
"""How long after the stack logs a command the drone's FC has it: the replay's --stick-delay-s.

    python3 -s tools/sysid/fit_stick_delay.py gollum/0185_auto --replay DIR

The stack stamps cmd.csv at the start of its control tick; the command goes out later in the tick,
its RC thread sends the latest at its own rate (onboard/msp/msp_rc.py, 100 Hz), the link carries it
and Betaflight takes it at the next receiver frame. csv/fc_rc.csv is Betaflight's own RC channels
(MSP_RC, polled at 5 Hz, stamped on receipt), so the lag that best maps the logged roll and pitch
sticks onto it is the whole path, plus the poll's reply time (csv/fc_imu.csv's request-to-reply
median) and the method's own lag (each command held to the next against a line through them).
The same fit on the simulator's MSP_RC in a replay with no delay (DIR: replay_sticks.py --lockstep
--fly-arg=--imu-out=DIR/imu.csv, whose rows lockstep_fly polls at 5 Hz too) gives the method's lag and
the simulator's own receiver path; the difference, less the reply time, is the delay to replay with.
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "betaflight"))
import replay_sticks  # noqa: E402


def lag(t_cmd, stick, t_rc, us):
    """The lag (s) that best maps the stick onto the channel, by least squares (scale and offset free)."""
    best = None
    for d in np.arange(0.0, 0.12, 0.0005):
        A = np.vstack([np.interp(t_rc - d, t_cmd, stick), np.ones_like(t_rc)]).T
        coef, *_ = np.linalg.lstsq(A, us, rcond=None)
        r = np.sum((A @ coef - us) ** 2)
        if best is None or r < best[1]:
            best = (d, r)
    return best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="the run, relative to the flight logs root (e.g. gollum/0185_auto) or a path")
    ap.add_argument("--replay", required=True, help="a replay_sticks.py --lockstep --out with no stick delay and imu.csv")
    a = ap.parse_args()
    run = a.run if os.path.isdir(a.run) else os.path.join(replay_sticks.flightlogs_root(), a.run)
    rd = lambda name: replay_sticks.read_csv(os.path.join(run, "csv", name))  # noqa: E731
    col = lambda L, k: np.array([float(x[k]) for x in L])  # noqa: E731

    rows = replay_sticks.window(rd("cmd.csv"))
    t0 = float(rows[0]["t_mono_s"])
    tc = col(rows, "t_mono_s") - t0
    rc = rd("fc_rc.csv")
    tr = col(rc, "t_mono_s") - t0
    keep = (tr > tc[0] + 1.0) & (tr < tc[-1] - 1.0)
    imu = rd("fc_imu.csv")
    reply = float(np.median(col(imu, "t_mono_s") - col(imu, "t_sent")))

    st = replay_sticks.read_csv(os.path.join(a.replay, "replay_sticks.csv"))
    sim_rc = [x for x in replay_sticks.read_csv(os.path.join(a.replay, "imu.csv")) if x["stream"] == "rc"]
    ts, trs = col(st, "t"), col(sim_rc, "t") - replay_sticks.T_PRE
    keep_s = (trs > ts[0] + 1.0) & (trs < ts[-1] - 1.0)

    out = []
    for ch, k, ks in ((0, "stick_r", "roll"), (1, "stick_p", "pitch")):
        real = lag(tc, col(rows, k), tr[keep], col(rc, "fn%d" % ch)[keep])
        sim = lag(ts, col(st, ks), trs[keep_s], col(sim_rc, "v%d" % ch)[keep_s])
        out.append(real - sim - reply)
        print("%-5s logged command to the FC's RC: the drone %.1f ms, the simulator %.1f ms" % (ks, 1000 * real, 1000 * sim))
    print("MSP reply time (fc_imu.csv, median) %.1f ms; stick delay %.1f ms (roll %.1f, pitch %.1f): "
          "replay with --fly-arg=--stick-delay-s=%.3f" % (1000 * reply, 1000 * np.mean(out), 1000 * out[0], 1000 * out[1], np.mean(out)))


if __name__ == "__main__":
    main()
