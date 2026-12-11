#!/usr/bin/env python3
"""Threshold B of docs/architecture/simulator.md §7.2 (and postdiction 3 of §7.3): the attitude loop's
response, stick to FC attitude, the drone's against the simulator's on the same sticks.

    python3 -s tools/sysid/score_response.py gollum/0185_auto --replay DIR

DIR is tools/betaflight/replay_sticks.py's --out (replay_sticks.csv, the sticks the run streamed;
sitl_fly.csv, the simulator's MSP_ATTITUDE on them). Per axis (roll, pitch), both at 100 Hz:
H(f) = P_xy / P_xx from the stick to MSP_ATTITUDE (Welch: Hann segments of --seg-s, half overlapped),
then the fit of Neel's model, g e^(-2 pi i f T_d) / (1 + 2 pi i f tau), over 0.25-3 Hz weighted by the
coherence: T_d and tau on a grid, g (deg per unit stick) by least squares at each. Segments that hold
an upset the sticks did not command (the log's roll or pitch past --upset-deg, a gate touched) are
left out, as Neel masked 0185's gate-9 event.

Pass (§7.2): T_d within +-10 ms, tau within +-20 %, g within +-5 % of the run's (the threshold's
"+-0.05" read as relative: g here is in deg per unit stick, not normalised to the angle limit).
"""
import argparse
import csv
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools", "betaflight"))
import replay_sticks  # noqa: E402

FS = 100.0


def spectra(x, y, n, keep):
    """Welch auto and cross spectra over the segments `keep` allows; (f, Pxx, Pyy, Pxy, segments)."""
    w = np.hanning(n)
    pxx = pyy = pxy = 0.0
    used = 0
    for s in range(0, len(x) - n + 1, n // 2):
        if not keep[s:s + n].all():
            continue
        X = np.fft.rfft((x[s:s + n] - x[s:s + n].mean()) * w)
        Y = np.fft.rfft((y[s:s + n] - y[s:s + n].mean()) * w)
        pxx, pyy, pxy = pxx + np.abs(X) ** 2, pyy + np.abs(Y) ** 2, pxy + np.conj(X) * Y
        used += 1
    return np.fft.rfftfreq(n, 1.0 / FS), pxx, pyy, pxy, used


def fit(f, h, coh, f_lo=0.25, f_hi=3.0):
    """g e^(-i w T) / (1 + i w tau) to H over the band, weighted by the coherence: (g, T, tau, residual)."""
    m = (f >= f_lo) & (f <= f_hi)
    w, hb, wt = 2 * np.pi * f[m], h[m], coh[m]
    best = None
    for tau in np.arange(0.005, 0.6, 0.0025):
        lag = 1.0 / (1.0 + 1j * w * tau)
        for T in np.arange(0.0, 0.25, 0.0005):
            M = np.exp(-1j * w * T) * lag
            g = np.sum(wt * np.real(hb * np.conj(M))) / np.sum(wt * np.abs(M) ** 2)
            r = np.sum(wt * np.abs(hb - g * M) ** 2)
            if best is None or r < best[3]:
                best = (g, T, tau, r)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="the run, relative to the flight logs root (e.g. gollum/0185_auto) or a path")
    ap.add_argument("--replay", required=True, help="replay_sticks.py's --out for this run")
    ap.add_argument("--seg-s", type=float, default=10.24, help="Welch segment, s (default 10.24: 0.1 Hz bins)")
    ap.add_argument("--upset-deg", type=float, default=25.0, help="as score_horizon.py")
    a = ap.parse_args()
    run = a.run if os.path.isdir(a.run) else os.path.join(replay_sticks.flightlogs_root(), a.run)
    rep = os.path.abspath(os.path.expanduser(a.replay))

    rows = replay_sticks.window(replay_sticks.read_csv(os.path.join(run, "csv", "cmd.csv")))
    t0 = float(rows[0]["t_mono_s"])
    st = replay_sticks.read_csv(os.path.join(rep, "replay_sticks.csv"))
    sim = replay_sticks.read_csv(os.path.join(rep, "sitl_fly.csv"))
    att = replay_sticks.read_csv(os.path.join(run, "csv", "fc_attitude.csv"))
    col = lambda L, k: np.array([float(x[k]) for x in L])  # noqa: E731
    t_st, t_sim, t_att = col(st, "t"), col(sim, "t") - replay_sticks.T_PRE, col(att, "t_mono_s") - t0
    end = min(t_st[-1], t_sim[-1], t_att[-1])
    t = np.arange(0.0, end, 1.0 / FS)
    real = {k: np.interp(t, t_att, col(att, k + "_deg")) for k in ("roll", "pitch")}
    upset = (np.abs(real["roll"]) > a.upset_deg) | (np.abs(real["pitch"]) > a.upset_deg)
    keep = ~np.convolve(upset, np.ones(int(2 * FS) + 1), "same").astype(bool)   # and a second either side
    n = int(round(a.seg_s * FS))

    print("attitude response of %s over %.0f s: stick to MSP_ATTITUDE, fitted 0.25-3 Hz; %.0f s left out (upsets past %.0f deg)" % (
        os.path.basename(run), end, (~keep).sum() / FS, a.upset_deg))
    print("%-6s %-10s %4s %10s %8s %8s %8s" % ("axis", "", "segs", "g deg/u", "T_d ms", "tau ms", "coh"))
    verdict = []
    for axis in ("roll", "pitch"):
        x = np.interp(t, t_st, col(st, axis))
        got = {}
        for name, y in (("drone", real[axis]), ("simulator", np.interp(t, t_sim, col(sim, "bf_" + axis)))):
            f, pxx, pyy, pxy, used = spectra(x, y, n, keep)
            h, coh = pxy / pxx, np.abs(pxy) ** 2 / (pxx * pyy)
            g, T, tau, _ = fit(f, h, coh)
            band = (f >= 0.25) & (f <= 3.0)
            got[name] = (g, T, tau)
            print("%-6s %-10s %4d %10.2f %8.1f %8.1f %8.2f" % (axis, name, used, g, 1000 * T, 1000 * tau, coh[band].mean()))
        (gr, Tr, taur), (gs, Ts, taus) = got["drone"], got["simulator"]
        ok = abs(Ts - Tr) <= 0.010 and abs(taus / taur - 1) <= 0.20 and abs(gs / gr - 1) <= 0.05
        verdict.append("%s: T_d %+.1f ms, tau %+.0f %%, g %+.1f %% -> %s" % (
            axis, 1000 * (Ts - Tr), 100 * (taus / taur - 1), 100 * (gs / gr - 1), "pass" if ok else "FAIL"))
    print("threshold B: " + "; ".join(verdict))


if __name__ == "__main__":
    main()
