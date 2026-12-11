"""The control arithmetic both flight-stack laws share, in one copy each.

Only the blocks that were provably IDENTICAL in hover_controller.py and
geo_tracker.py are here. What differs between the two laws is left where it is,
because the difference is the law, not duplication:

  * the body-rate DEMAND (`w_raw`). The cascade builds it from one kp vector and
    a slew-derived feed-forward; the tracker builds it per axis from an
    exogenous accel reference and a separate yaw feed-forward gain. Same shape,
    different control laws -- forcing one signature would change numbers.
  * ALTITUDE -> throttle. Four copies, four deliberately different clamp
    policies: hover_controller tilt-compensates and floors at a fraction of
    hover; FlightLaw band-clamps around hover with richer anti-windup and no
    tilt compensation; baro_hover and gate_center_hover are bench tools with
    their own tests that never fly the course. Collapsing them is a behaviour
    change, not a refactor, so it is deliberately not done here.
"""
import math

import numpy as np

from aigp.mathx import clamp

G = 9.80665


def tilt_from_accel(a_ne, yaw, tilt_max):
    """Horizontal accel demand -> (roll_des, pitch_des) in the heading frame.

    FRD: +roll is right-wing-down (accelerates right), +pitch is nose-up
    (accelerates backward), which is why pitch takes the minus sign.
    Byte-identical to hover_controller.py's block and geo_tracker.py's.
    """
    cy, sy = math.cos(yaw), math.sin(yaw)
    a_fwd = cy * a_ne[0] + sy * a_ne[1]
    a_rgt = -sy * a_ne[0] + cy * a_ne[1]
    roll_des = clamp(math.atan2(a_rgt, G), -tilt_max, tilt_max)
    pitch_des = clamp(-math.atan2(a_fwd, G), -tilt_max, tilt_max)
    return roll_des, pitch_des


def tilt_from_accel_vector(a_cmd, yaw, tilt_max):
    """The whole acceleration demand (NED, the vertical included) -> (roll_des, pitch_des), the
    attitude that points the thrust along it (--course-tilt-vector 1, 2026-10-14).

    tilt_from_accel reads each horizontal axis against g alone: right in level flight at small
    angles, but a climb's thrust is larger than g, so the same angle then delivers more horizontal
    acceleration than asked (at a 9 m/s^2 climb, 1.9 times), a dive's less, and two axes at 40 deg
    each are a 54 deg tilt. Here the thrust vector is f = (a_fwd, a_rgt, up = g - a_d), and the
    ZYX attitude whose body -z lies along it is pitch = -atan2(a_fwd, up), roll =
    atan2(a_rgt, hypot(a_fwd, up)): cos(roll) cos(pitch) = up / |f| exactly, so the
    tilt-compensated collective delivers |f|."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    a_fwd = cy * a_cmd[0] + sy * a_cmd[1]
    a_rgt = -sy * a_cmd[0] + cy * a_cmd[1]
    up = max(G - float(a_cmd[2]), 1e-6)
    roll_des = clamp(math.atan2(a_rgt, math.hypot(a_fwd, up)), -tilt_max, tilt_max)
    pitch_des = clamp(-math.atan2(a_fwd, up), -tilt_max, tilt_max)
    return roll_des, pitch_des


def rate_shape(w_cmd, w_raw, dt, lim, ang_accel_max, rate_tau):
    """Bound a raw body-rate demand, then slew and low-pass it.

    Three stages, in this order and no other: clip to the per-axis rate limit,
    bound the CHANGE by the angular-acceleration limit, then a one-pole filter
    with time constant `rate_tau`. Byte-identical to both callers' blocks.
    """
    w_raw = np.clip(w_raw, -lim, lim)
    dw = np.clip(w_raw - w_cmd, -ang_accel_max * dt, ang_accel_max * dt)
    return w_cmd + (dt / (rate_tau + dt)) * dw, w_raw
