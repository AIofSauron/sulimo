"""Scalar helpers the whole stack shares.

`clamp` and `wrap_pi` had five identical copies (geo_tracker, hover_controller,
gate_hold, baro_hover, yaw_plan). Bodies here are byte-identical to those, so
importing this changes nothing.

`unwrap_to` is new, and exists because of a real bug: geo_tracker accumulated
its yaw reference without wrapping and logged the accumulator, so course.csv
carried yaw_ref 285.2 where the heading was -74.8, and a reference that had
frozen for eleven seconds read as a plausible number. Keep the accumulator
unwrapped (so a rate is continuous across the branch cut) and publish wrapped.
"""
import math


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def unwrap_to(psi, target):
    """`target` moved onto the branch nearest `psi`, so psi -> target is the
    short way round and their difference is a true angular step."""
    return psi + wrap_pi(target - psi)
