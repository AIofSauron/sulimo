"""Trajectory: what the drone should be doing, independent of how it gets there.

yaw.py holds the heading laws -- one class each, behind a registry, since
2026-09-20. A source returns None to hold and cannot latch, which is the whole
reason this package exists: the old follow guard pinned the target to the held
heading and tested the error against the quantity it froze, so once it fired it
could never un-fire, and 0134/0135 crossed gate 6 nose-backwards.

A CourseTrajectory that composes a path and a YawSource into one validated
object is the natural next step; today geo_tracker.GeometricTracker holds both
and validates the pair at construction (an unknown yaw name raises there, and
PlanYaw.validate is the plan's span check, in one place).
"""
from abc import ABC, abstractmethod


class Trajectory(ABC):
    """Produces a Reference. Owns the position, the speed AND the heading, so a
    path and a heading cannot be selected independently and disagree."""

    @abstractmethod
    def reset(self, *args, **kw):
        """Engage from the current state."""

    @abstractmethod
    def step(self, *args, **kw):
        """Advance one tick and return the reference for it."""

    @property
    @abstractmethod
    def done(self):
        """True once the trajectory has nothing left to ask for."""
