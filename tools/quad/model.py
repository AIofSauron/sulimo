"""A generic quadrotor's flight dynamics: the textbook model, as the open-source simulators write it.

    P = model.load()                            # tools/quad/quad8.yaml: a generic 8-inch quad
    x = model.hover_state(P, p_ned, yaw)        # in the air at rest, the rotors at the hover's speed
    x = model.step(P, x, omega_cmd, dt)         # one RK4 step; the four rotors' speed commands, rad/s

The model is the one RotorS (Furrer et al. 2016), RotorPy (Folk et al. 2023) and Flightmare
(Song et al. 2021) integrate, cut to its simplest form:

    body     p' = v
             v' = g e3 - (T / m) R e3 - R D R^T v - c_q |v| v        thrust along body -z
             q' = q (x) (0, w) / 2
             J w' = tau - w x J w
    rotors   f_i = k_f W_i^2 along body -z, and a reaction torque s_i k_m W_i^2 about body z
             T = sum f_i;   tau = sum r_i x (0, 0, -f_i) + sum s_i k_m W_i^2 e3
    motors   W_i' = (clip(W_cmd_i, W_min, W_max) - W_i) / tau_m            first order
    drag     D = diag(d_x, d_y, d_z): the rotors' drag, linear in the body frame (Faessler,
             Franchi and Scaramuzza 2018; RotorS's rotorDragCoefficient at the hover's rotor
             speed); c_q |v| v: the body's parasitic drag (RotorPy's)

k_f and k_m come from the propeller's static coefficients (T = C_T rho n^2 D^4, P = C_P rho n^3 D^5,
n in rev/s): k_f = C_T rho D^4 / (4 pi^2), k_m = C_P rho D^5 / (8 pi^3).

Not modelled, on purpose: blade flapping, the rotors' gyroscopic torque, the loss of thrust in a
climb or in forward flight, ground effect (there is no ground: it starts and ends in the air), the
battery, an FC. Each is a term added to deriv() when the logs say it matters. The parameters are
a file (quad8.yaml), each marked measured, a simulator's, or an estimate.

Frames as the stack's: NED world, FRD body, the quaternion (w, x, y, z) body to world. Rotors in a
QUADX, numbered as native/sim/quad_plant.hpp numbers them: front-right, rear-right, rear-left,
front-left; front-right and rear-left turn counter-clockwise seen from above, so their reaction
torque yaws the body right (s = +1).

The state is one flat array of 17: p (3), v (3), q (4), w (3), the rotor speeds W (4).
"""
import math
import os
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G = 9.80665
E3 = np.array([0.0, 0.0, 1.0])

# the state's slices
P_, V_, Q_, W_, R_ = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), slice(13, 17)


@dataclass
class Params:
    """One airframe. Everything SI; `load` reads it from a file."""
    mass: float
    arm: float
    inertia: np.ndarray            # (ixx, iyy, izz), kg m^2
    prop_d: float
    ct: float
    cp: float
    rho: float
    omega_max: float
    omega_min: float
    tau_m: float
    drag_lin: np.ndarray           # (d_x, d_y, d_z), 1/s, body frame
    drag_quad: float               # 1/m
    name: str = "quad"
    # derived (__post_init__)
    kf: float = field(init=False)
    km: float = field(init=False)
    J: np.ndarray = field(init=False)
    J_inv: np.ndarray = field(init=False)
    r: np.ndarray = field(init=False)          # (4, 3) the rotors' positions, body FRD
    spin: np.ndarray = field(init=False)       # (4,) +1: the reaction torque yaws right
    A: np.ndarray = field(init=False)          # (4, 4): rotor thrusts -> (T, tau_x, tau_y, tau_z)
    A_inv: np.ndarray = field(init=False)

    def __post_init__(self):
        self.inertia = np.asarray(self.inertia, float)
        self.drag_lin = np.asarray(self.drag_lin, float)
        self.kf = self.ct * self.rho * self.prop_d ** 4 / (4.0 * math.pi ** 2)
        self.km = self.cp * self.rho * self.prop_d ** 5 / (8.0 * math.pi ** 3)
        self.J = np.diag(self.inertia)
        self.J_inv = np.diag(1.0 / self.inertia)
        h = self.arm / math.sqrt(2.0)
        self.r = np.array([[h, h, 0.0], [-h, h, 0.0], [-h, -h, 0.0], [h, -h, 0.0]])
        self.spin = np.array([1.0, -1.0, 1.0, -1.0])
        # tau = r x (0, 0, -f) = (-r_y f, r_x f, 0); the reaction torque s k_m W^2 = s (k_m / k_f) f
        self.A = np.vstack([np.ones(4), -self.r[:, 1], self.r[:, 0], self.spin * self.km / self.kf])
        self.A_inv = np.linalg.inv(self.A)

    # the rotors' thrust range, N each
    @property
    def f_max(self):
        return self.kf * self.omega_max ** 2

    @property
    def f_min(self):
        return self.kf * self.omega_min ** 2

    @property
    def omega_hover(self):
        return math.sqrt(self.mass * G / (4.0 * self.kf))

    @property
    def twr(self):
        return 4.0 * self.f_max / (self.mass * G)

    @property
    def radius(self):
        """The prop tips' circle: what touches a gate."""
        return self.arm + self.prop_d / 2.0

    def summary(self):
        return (f"{self.name}: {self.mass:.2f} kg, arm {self.arm:.3f} m, {self.prop_d / 0.0254:.0f}-inch props, "
                f"k_f {self.kf:.3e} N/(rad/s)^2, k_m/k_f {self.km / self.kf:.4f} m, hover {self.omega_hover:.0f} rad/s, "
                f"ceiling {self.omega_max:.0f} rad/s ({self.f_max:.1f} N a rotor, thrust/weight {self.twr:.2f}), "
                f"tau_m {self.tau_m * 1000:.0f} ms")


def load(path=os.path.join(HERE, "quad8.yaml")):
    """A Params from a parameter file (quad8.yaml's layout)."""
    import yaml
    with open(path, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    a, r, g = d["airframe"], d["rotor"], d["drag"]
    return Params(mass=float(a["mass_kg"]), arm=float(a["arm_m"]), inertia=[a["ixx"], a["iyy"], a["izz"]],
                  prop_d=float(r["prop_d_m"]), ct=float(r["ct"]), cp=float(r["cp"]), rho=float(r["rho"]),
                  omega_max=float(r["omega_max"]), omega_min=float(r["omega_min"]), tau_m=float(r["tau_m"]),
                  drag_lin=[float(x) for x in g["lin"]], drag_quad=float(g["quad"]),
                  name=os.path.splitext(os.path.basename(path))[0])


# ---- rotations ------------------------------------------------------------------------------------

def rot(q):
    """The rotation matrix of a unit quaternion (w, x, y, z): body to world."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_of_rot(R):
    """(w, x, y, z) of rotation matrices, (..., 3, 3) -> (..., 4), w >= 0."""
    R = np.asarray(R, float)
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    q = np.concatenate([xyzw[:, 3:4], xyzw[:, :3]], axis=1)
    q *= np.where(q[:, :1] < 0.0, -1.0, 1.0)
    return q.reshape(R.shape[:-2] + (4,))


def quat_of_yaw(yaw):
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


def rpy(q):
    """ZYX roll, pitch, yaw of a quaternion, rad."""
    R = rot(q)
    return np.array([math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1.0, min(1.0, R[2, 0]))), math.atan2(R[1, 0], R[0, 0])])


def tilt(q):
    """The angle between body -z and up, rad."""
    w, x, y, z = q
    return math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))


# ---- the dynamics -------------------------------------------------------------------------------

def hover_state(P, p, yaw=0.0):
    """At rest at `p` (NED), level, heading `yaw`, the rotors at the hover's speed."""
    x = np.zeros(17)
    x[P_] = p
    x[Q_] = quat_of_yaw(yaw)
    x[R_] = P.omega_hover
    return x


def wrench(P, omega):
    """(T, tau) of four rotor speeds: collective thrust N, body torque N m."""
    u = P.A @ (P.kf * np.square(omega))
    return u[0], u[1:]


def accel(P, q, v, T):
    """The acceleration (NED) for attitude q, velocity v, collective thrust T."""
    R = rot(q)
    vb = R.T @ v
    fb = -P.drag_lin * vb
    fb[2] -= T / P.mass
    return G * E3 + R @ fb - P.drag_quad * math.sqrt(v @ v) * v


def deriv(P, x, omega_cmd):
    v, q, w, om = x[V_], x[Q_], x[W_], x[R_]
    T, tau = wrench(P, om)
    xd = np.empty(17)
    xd[P_] = v
    xd[V_] = accel(P, q, v, T)
    qw, qx, qy, qz = q
    wx, wy, wz = w
    xd[Q_] = 0.5 * np.array([-qx * wx - qy * wy - qz * wz, qw * wx + qy * wz - qz * wy,
                             qw * wy - qx * wz + qz * wx, qw * wz + qx * wy - qy * wx])
    Jw = P.inertia * w
    xd[W_] = (tau - np.cross(w, Jw)) / P.inertia
    xd[R_] = (np.clip(omega_cmd, P.omega_min, P.omega_max) - om) / P.tau_m
    return xd


def step(P, x, omega_cmd, dt):
    """One fourth-order Runge-Kutta step of `dt` s, the commands held over it."""
    k1 = deriv(P, x, omega_cmd)
    k2 = deriv(P, x + 0.5 * dt * k1, omega_cmd)
    k3 = deriv(P, x + 0.5 * dt * k2, omega_cmd)
    k4 = deriv(P, x + dt * k3, omega_cmd)
    y = x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    y[Q_] /= np.linalg.norm(y[Q_])
    return y
