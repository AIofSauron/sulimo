#!/usr/bin/env python3
"""Plot a gen_traj table: top view coloured by speed with the gates, height, speed and heading.

    python3 tools/traj/plot_traj.py TRAJ.csv KEYFRAMES.txt OUT.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    csv, kf_path, out = sys.argv[1:4]
    d = np.genfromtxt(csv, delimiter=",", names=True)
    gates, kf = [], []
    for line in open(kf_path):
        f = line.split()
        if f[0] == "gate":
            gates.append((f[1], *map(float, f[2:])))
        elif f[0] == "kf":
            kf.append(list(map(float, f[1:4])))
    kf = np.array(kf)
    speed = np.sqrt(d["vn"] ** 2 + d["ve"] ** 2 + d["vd"] ** 2)

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_subplot(1, 2, 1)
    sc = ax.scatter(d["pe"], d["pn"], c=speed, s=2, cmap="viridis")
    ax.plot(kf[:, 1], kf[:, 0], "k.", ms=3, label="keyframes")
    for lab, cn, ce, cd, an, ae, ad in gates:
        half = 1.4986 / 2
        ax.plot([ce - half * an, ce + half * an], [cn + half * ae, cn - half * ae], "r-", lw=3)
        ax.annotate(lab, (ce, cn), xytext=(4, 4), textcoords="offset points", color="r")
    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_aspect("equal")
    ax.legend(loc="lower left")
    fig.colorbar(sc, ax=ax, label="speed (m/s)")
    for i, (y, lab) in enumerate([(-d["pd"], "height (m)"), (speed, "speed (m/s)"), (np.degrees(d["psi"]), "heading (deg)")]):
        a = fig.add_subplot(3, 2, 2 * (i + 1))
        a.plot(d["t"], y)
        a.set_ylabel(lab)
        a.grid(True)
    a.set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
