"""Control: the laws that turn a State and a Reference into a Command.

kernels.py holds the arithmetic the laws share. The laws themselves still live
where they always have -- onboard/hover_controller.py, flight_client/geo_tracker.py,
the level law inside start_sequence.py -- and implement the ABC here.

WHAT THE ABC ENFORCES, and what it deliberately does not. Every controller must
have reset(), step() and a name, so one that forgets is a TypeError at
construction rather than an AttributeError mid-flight. It does not yet pin ONE
step() signature: the three laws take different arguments today (the cascade
takes an altitude reference separately, the tracker owns all three axes), and
unifying them on Reference/Command is a change to the numbers as well as the
shapes. The value objects exist (aigp.types) and the trajectory side already
speaks them; the controllers migrate behind a flight, not a refactor.
"""
from abc import ABC, abstractmethod

from aigp.registry import Registry

CONTROLLERS = Registry("controller")


class Controller(ABC):
    """State (+ a reference) -> what to send the FC."""

    @abstractmethod
    def reset(self, *args, **kw):
        """Engage from the current state. Bumpless: the reference starts at the
        drone, integrators at zero, held headings at the current heading."""

    @abstractmethod
    def step(self, *args, **kw):
        """One tick. Returns the demand; never writes it onto the caller."""

    @property
    def name(self):
        return getattr(type(self), "NAME", type(self).__name__)
