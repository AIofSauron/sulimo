"""The three value objects the stack passes around: State, Reference, Command.

One convention each, replacing three that disagreed. Before this, "the position
reference" was a NED 3-vector out of geo_tracker, an NE 2-vector out of the
circle generators, and an up-positive scalar (`z_ref_up`) walked inline in the
phase machine -- and the course path's output had to be repacked into a fake
dict, with a key renamed, before the shared stick converter would take it.

Frames, everywhere here: world NED (x north, y east, z DOWN), body FRD, angles
in radians, +roll right-wing-down, +pitch nose-up. Altitude is NEVER carried
up-positive in these objects; `-ref.p[2]` is the height when something needs it.
"""
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class RefMode(Enum):
    """How much of a Reference the controller should track.

    This is how a trajectory tells a controller to stop holding position without
    anyone reaching into the controller: GateHold used to reassign
    HoverController.hold every tick from outside, because the ANCHOR knew the
    landmark had gone stale and the controller did not. The trajectory knows;
    the reference says so; the controller reads it.
    """
    FULL = "full"           # track position, velocity and yaw
    VELOCITY = "velocity"   # track velocity and yaw only: no position term
    LEVEL = "level"         # hold level and yaw; altitude only


@dataclass(frozen=True)
class State:
    """What the controller is given. Assembled once per tick."""
    t: float                       # the control clock, s (0 at engage)
    p: np.ndarray                  # (3,) NED, m
    v: np.ndarray                  # (3,) NED, m/s
    rpy: np.ndarray                # (3,) rad -- the attitude the law must use
    w: np.ndarray                  # (3,) FRD, rad/s, bias-corrected
    z_up: float = 0.0              # the altitude SOURCE, which may not be -p[2]
    vz_up: float = 0.0
    sigma_p: float = 0.0           # for the watchdogs, not the law
    u_hover: float = 0.0           # the battery-compensated hover throttle, THIS tick

    # rpy is deliberately its own field rather than a quaternion: under
    # --att-source fc the board mixes the FC's roll and pitch with the ESKF's yaw,
    # and that mixing is load-bearing (the FC's yaw is its own heading since boot).
    # Hiding it behind a quaternion would be a behaviour change.


@dataclass(frozen=True)
class Reference:
    """What a Trajectory produces: four degrees of freedom, and nothing else.

    yaw is WRAPPED to (-pi, pi]; yaw_rate is the reference's own rate, which is
    the feed-forward term. Keeping the two together in one object is the point:
    a path and a heading that can disagree is what flew gate 6 backwards.
    """
    p: np.ndarray                  # (3,) NED, m
    v: np.ndarray                  # (3,) NED, m/s
    a: np.ndarray                  # (3,) NED, m/s^2 -- feed-forward
    yaw: float                     # rad, wrapped
    yaw_rate: float = 0.0          # rad/s
    s: float = 0.0                 # arc length, for the log
    mode: RefMode = RefMode.FULL
    done: bool = False

    @property
    def z_up(self):
        return -float(self.p[2])

    @property
    def vz_up(self):
        return -float(self.v[2])


@dataclass(frozen=True)
class Command:
    """What a Controller produces: what actually goes to the FC.

    Throttle is RETURNED, not set as a side effect on the caller -- `self.thr`
    was assigned inside command() and read afterwards. `diag` is everything
    worth logging and nothing the flight path reads.
    """
    sticks: tuple                  # (roll, pitch, yaw), each in [-1, 1]
    throttle: float                # fraction of full
    att_ref: np.ndarray            # (2,) rad -- ANGLE mode's tilt demand
    w_cmd: np.ndarray              # (3,) FRD, rad/s
    diag: dict = field(default_factory=dict)
