"""Estimation: the interface the rest of the stack talks to, above the filter.

The ABC sits HERE and not on the filter's own inheritance chain, deliberately.
The C++ backend is a pybind11 class whose metaclass is `pybind11_type`; mixing
that with `ABCMeta` in one MRO is a `TypeError: metaclass conflict` at import,
and a combined metaclass only "fixes" it by making this package import the .so,
which would break every Python-only run. So:

    Estimator(ABC)            <- @abstractmethod enforcement, no pybind11 here
      +- the board's wrapper   (onboard/start_sequence.py: thread, lock, units)
            owns one of
            +- eskf15.PythonESKF15  ]  true siblings of eskf15.ESKF15Base,
            +- eskf15.NativeESKF15  ]  plain classes, pybind11 lives there

A subclass that forgets a method fails at construction -- on the board that is
PREFLIGHT, not the first tick of a phase.
"""
from abc import ABC, abstractmethod


class Estimator(ABC):
    """What the flight app needs of an estimator, and nothing more.

    Deliberately NOT a uniform `apply(Measurement)` surface. `predict` runs at
    ~200 Hz and eskf15 documents it as already ~97 % CPython and numpy dispatch
    overhead; wrapping every IMU sample in a tagged object costs real time for no
    clarity, and the update kinds genuinely differ (an IMU sample has no capture
    epoch and no accept/reject; a map frame has both, plus a rewind scope). The
    vision path IS unified, on map_fusion.FrameResult.
    """

    @abstractmethod
    def on_imu(self, t, acc, gyr):
        """One IMU sample, in the FC's own frame and units."""

    @abstractmethod
    def on_attitude(self, t, roll_deg, pitch_deg):
        """The FC's own levelled attitude: the level_fc channel."""

    @abstractmethod
    def seed(self, stats, yaw_rad):
        """Seed gravity, attitude and gyro bias from a rest window."""

    @abstractmethod
    def set_armed(self):
        """Latch armed: closes the pad-only channels and inflates the bias prior."""

    @abstractmethod
    def pose(self):
        """(p, v, rpy, ...) for the controller, under whatever lock applies."""

    @abstractmethod
    def rest_window(self, seconds):
        """Collect a rest window for seed()."""
