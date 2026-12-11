"""The controller that flies the model along a timed path: the geometric tracking controller on SE(3)
of Lee, Leok and McClamroch 2010, with the differential-flatness feed-forward of Mellinger and
Kumar 2011 (the reference's attitude rates and their rates, from timing.Fit.sample).

    ctl = control.Geometric(P)
    omega_cmd = ctl(x, ref)          # x: model state; ref: one row of the sampled trajectory

    force     F = m (a_d - g) + m (R D R^T v + c_q |v| v) - k_p e_p - k_v e_v     (NED; the drag
              compensated with the model's own drag at the current attitude)
    attitude  b3_d = -F / |F| (thrust is along body -z), b1_d as close to the reference's own body
              x as b3_d allows (Lee's b1d); T = -F . b3 (the current body z)
    torque    tau = -k_R e_R - k_w e_w + w x J w - J ([w]x R^T R_d w_d - R^T R_d w_d')
              e_R = vee(R_d^T R - R^T R_d) / 2,   e_w = w - R^T R_d w_d
    mixer     the rotors' thrusts A^-1 (T, tau), clipped to the rotors' range, as speed commands

It is not the stack's controller, nor Betaflight: it is the textbook loop the literature flies a
flat trajectory with, so that what the model does is the trajectory's doing. Gains are set as
natural frequencies (k_p = m wn^2, k_v = 2 zeta m wn; k_R = J wn^2, k_w = 2 zeta J wn).
"""
import math

import numpy as np

from model import G, rot, W_, V_, Q_, P_


def vee(M):
    return np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) * 0.5


def hat(w):
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


class Geometric:
    def __init__(self, P, wn_pos=2.5, zeta_pos=0.9, wn_att=16.0, zeta_att=0.9, wn_yaw=6.0):
        self.P = P
        self.kp = P.mass * wn_pos ** 2
        self.kv = 2.0 * zeta_pos * wn_pos * P.mass
        wn = np.array([wn_att, wn_att, wn_yaw])
        self.kR = P.inertia * wn ** 2
        self.kw = 2.0 * zeta_att * P.inertia * wn
        self.saturated = 0                     # ticks with a rotor at its range's end

    def __call__(self, x, ref):
        P = self.P
        p, v, q, w = x[P_], x[V_], x[Q_], x[W_]
        R = rot(q)
        drag = R @ (P.drag_lin * (R.T @ v)) + P.drag_quad * math.sqrt(v @ v) * v
        F = P.mass * (ref["a"] - np.array([0.0, 0.0, G]) + drag) - self.kp * (p - ref["p"]) - self.kv * (v - ref["v"])
        b3 = -F / np.linalg.norm(F)
        b2 = np.cross(b3, ref["xb"])                # b1d: the reference's own body x, so with no
                                                    # feedback R_d IS the reference's attitude
        b2 /= np.linalg.norm(b2)
        Rd = np.column_stack([np.cross(b2, b3), b2, b3])
        T = -F @ R[:, 2]
        eR = vee(Rd.T @ R - R.T @ Rd)
        RtRd = R.T @ Rd
        wd = RtRd @ ref["w"]
        ew = w - wd
        tau = (-self.kR * eR - self.kw * ew + np.cross(w, P.inertia * w)
               - P.inertia * (hat(w) @ wd - RtRd @ ref["w_dot"]))
        f = P.A_inv @ np.concatenate([[T], tau])
        fc = np.clip(f, P.f_min, P.f_max)
        if np.any(fc != f):
            self.saturated += 1
        return np.sqrt(fc / P.kf)
