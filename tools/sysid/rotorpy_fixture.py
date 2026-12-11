#!/usr/bin/env python3
"""The rigid body and rotors' external reference: a trajectory from RotorPy (Folk et al., UPenn,
github.com/spencerfolk/rotorpy) for test_plant to fly against (docs/architecture/simulator.md §8).

    python3 -s tools/sysid/rotorpy_fixture.py --rotorpy ~/rotorpy_pkgs \\
        --out ros2_ws/src/aigp_core/test/fixtures/rotorpy_tumble.csv

Run once, outside the model: RotorPy is not a dependency of anything here (installed into its own
directory: `python3 -m pip install --target DIR rotorpy`; --rotorpy is that directory). It flies
a quadcopter with Gollum's mass, inertia, arm and rotor coefficients on rotor-speed commands that
excite every axis (each rotor a different sinusoid about the hover's speed, 3 s), with its
aerodynamics off and its motors' first-order lag, integrated tightly (DOP853, rtol 1e-11), and
writes every 1 ms the rotor speeds it actually turned and the body's state. test_plant integrates
its own rigid body (sim/rigid_body.hpp, RK4 at 1 ms) on those rotor speeds through its own rotor
geometry and spins, and must land on the same trajectory.

What the reference covers and what it does not: Newton-Euler, the quaternion's kinematics, the
rotors' positions, the thrust's direction and the reaction torque's sign. RotorPy has no rotor
gyroscopic term (test_plant's free-body test covers it against conservation) and its rotor model
is k_eta w^2 / k_m w^2, so the prop curve's J dependence is not compared.

Frames: RotorPy's world is z up and its body x forward, y left, z up; this file writes the
plant's NED / FRD (a half turn about x: (x, -y, -z), the quaternion (w, x, -y, -z)). Its gravity
is set to the plant's 9.80665.
"""
import argparse
import math
import os
import sys

MASS, IXX, IYY, IZZ = 1.745, 0.007, 0.009, 0.013          # sim/plant.hpp PlantParams' defaults
ARM, ABOVE_CG = 0.17, 0.03
CT0, CP0, D, RHO = 0.13, 0.050, 0.2032, 1.18
G = 9.80665
K_ETA = CT0 * RHO * D ** 4 / (4 * math.pi ** 2)            # T = k_eta w^2
K_M = CP0 * RHO * D ** 5 / (8 * math.pi ** 3)              # Q = k_m w^2
SPINS = [-1, 1, -1, 1]                                     # the plant's: +1 about +z FRD (clockwise from above)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rotorpy", required=True, help="the directory RotorPy was pip-installed into (--target)")
    ap.add_argument("--out", required=True, help="the CSV to write")
    a = ap.parse_args()
    sys.path.insert(0, os.path.expanduser(a.rotorpy))
    import importlib.metadata
    import numpy as np
    from rotorpy.vehicles.multirotor import Multirotor
    version = importlib.metadata.version("rotorpy")

    h = ARM / math.sqrt(2.0)
    # the plant's hubs FRD (FR, RR, RL, FL), into RotorPy's FLU: (x, -y, -z)
    hubs_frd = [(h, h, -ABOVE_CG), (-h, h, -ABOVE_CG), (-h, -h, -ABOVE_CG), (h, -h, -ABOVE_CG)]
    flu = {"r%d" % (k + 1): np.array([x, -y, -z]) for k, (x, y, z) in enumerate(hubs_frd)}
    params = {"mass": MASS, "Ixx": IXX, "Iyy": IYY, "Izz": IZZ, "Ixy": 0.0, "Iyz": 0.0, "Ixz": 0.0,
              "num_rotors": 4, "rotor_radius": D / 2, "rotor_pos": flu,
              # a reaction torque about +z FLU (up) comes from a rotor turning clockwise seen from above:
              # RotorPy's +1 is the plant's spin +1
              "rotor_directions": np.array(SPINS), "rI": np.zeros(3),
              "c_Dx": 0.0, "c_Dy": 0.0, "c_Dz": 0.0, "k_eta": K_ETA, "k_m": K_M, "k_d": 0.0, "k_z": 0.0,
              "k_h": 0.0, "k_flap": 0.0, "tau_m": 0.02, "rotor_speed_min": 0.0, "rotor_speed_max": 3000.0,
              "motor_noise_std": 0.0, "k_w": 1, "k_v": 10, "kp_att": 0, "kd_att": 0}
    w_hover = math.sqrt(MASS * G / 4 / K_ETA)
    state0 = {"x": np.array([0.0, 0.0, 50.0]), "v": np.array([1.0, 0.5, 0.0]), "q": np.array([0.0, 0.0, 0.0, 1.0]),
              "w": np.zeros(3), "wind": np.zeros(3), "rotor_speeds": np.full(4, w_hover)}
    mr = Multirotor(params, initial_state=state0, control_abstraction="cmd_motor_speeds", aero=False,
                    enable_ground=False, integrator_kwargs={"method": "DOP853", "rtol": 1e-11, "atol": 1e-12})
    mr.g = G
    mr.weight = np.array([0.0, 0.0, -MASS * G])

    dt, steps = 0.001, 3000
    # each rotor its own sinusoid about the hover: roll, pitch, yaw and climb all excited
    amp, freq, phase = [0.06, 0.05, 0.07, 0.04], [1.3, 2.1, 0.9, 1.7], [0.0, 1.1, 2.3, 0.6]
    s = {k: np.array(v, dtype=float) for k, v in state0.items()}
    rows = []

    def row(t, s):
        x, v, q, w = s["x"], s["v"], s["q"], s["w"]       # q: [x, y, z, w] scalar last
        return [t] + list(s["rotor_speeds"]) + [x[0], -x[1], -x[2], v[0], -v[1], -v[2],
                                                 q[3], q[0], -q[1], -q[2], w[0], -w[1], -w[2]]
    rows.append(row(0.0, s))
    for k in range(steps):
        t = k * dt
        cmd = np.array([w_hover * (1 + amp[i] * math.sin(2 * math.pi * freq[i] * t + phase[i])) for i in range(4)])
        s = mr.step(s, {"cmd_motor_speeds": cmd}, dt)
        rows.append(row((k + 1) * dt, s))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("# RotorPy %s, tools/sysid/rotorpy_fixture.py; plant frames NED/FRD; k_eta %.10e k_m %.10e\n"
                % (version, K_ETA, K_M))
        f.write("t,w0,w1,w2,w3,px,py,pz,vx,vy,vz,qw,qx,qy,qz,wx,wy,wz\n")
        for r in rows:
            f.write(",".join("%.12g" % x for x in r) + "\n")
    print("rotorpy_fixture: %d rows, %.1f s -> %s; hover %.1f rad/s; end position %s" %
          (len(rows), steps * dt, a.out, w_hover, ", ".join("%.3f" % x for x in rows[-1][5:8])))


if __name__ == "__main__":
    main()
