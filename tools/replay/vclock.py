"""A virtual clock for the flight code: time moves only when the sequence sleeps.

Why. start_sequence.py is a set of threads on the wall clock (the poller, the RC stream, the
stall guard, the gate feeder, the 50 Hz control loop), so two runs of it on the same inputs
never interleave the same way and never compute the same numbers. The replay and the fake
flights need it to compute EXACTLY the same thing twice (docs/architecture/cpp-port-and-ros2.md,
"Verification"): that is what makes a later diff against the C++ mean something.

How. `time.monotonic`, `time.monotonic_ns` and `time.sleep` are replaced, but only for callers
in this repository's flight code (onboard/, onboard/msp/, flight_client/); the standard library
(threading, queue, multiprocessing, subprocess) keeps the real clock, so its timeouts still
expire. Everything that ran on a thread of its own is a TASK on this clock instead
(tools/replay/harness.py): the main thread's `time.sleep(dt)` runs every task due within `dt`, in
time order, each with the clock set to its own due time, then sets the clock to the end of the
sleep. One thread, one order, the same every run.

A task that itself sleeps (FakeLink paces its replies with time.sleep) does not move the clock:
a nested sleep returns at once. A thread other than the main one that calls a patched sleep
gets a real, zero-length one.
"""
import heapq
import itertools
import os
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_FLIGHT_DIRS = tuple(os.path.normcase(os.path.join(REPO, d)) + os.sep
                     for d in ("onboard", "flight_client"))

_real_monotonic = time.monotonic
_real_monotonic_ns = time.monotonic_ns
_real_sleep = time.sleep


class ReplayEnd(Exception):
    """Raised out of a sleep when the clock has passed its end: the inputs are exhausted."""


class VirtualClock:
    def __init__(self, t0):
        self.t = float(t0)
        self._q = []
        self._n = itertools.count()
        self._in_task = False
        self.end_t = None                 # past this, a main-thread sleep raises ReplayEnd (once)
        self.main = threading.main_thread()
        self.n_tasks = 0

    # -- the clock -----------------------------------------------------------------
    def now(self):
        return self.t

    def at(self, t, fn):
        """Run fn() when the clock reaches t (at once, on the next sleep, if t is past)."""
        heapq.heappush(self._q, (float(t), next(self._n), fn))

    def sleep(self, dt):
        if threading.current_thread() is not self.main or self._in_task:
            return
        self.run_until(self.t + max(0.0, float(dt or 0.0)))

    def run_until(self, target):
        while self._q and self._q[0][0] <= target:
            t, _, fn = heapq.heappop(self._q)
            if t > self.t:
                self.t = t
            self._in_task = True
            try:
                fn()
            finally:
                self._in_task = False
            self.n_tasks += 1
        if target > self.t:
            self.t = target
        if self.end_t is not None and self.t > self.end_t:
            end, self.end_t = self.end_t, None          # once: the sequence's own close must run
            raise ReplayEnd(f"the clock passed {end:.3f} s")


_module_is_flight = {}


def _is_flight(frame):
    """True when the caller's module lives in the flight code (cached by module name)."""
    g = frame.f_globals
    name = g.get("__name__", "")
    hit = _module_is_flight.get(name)
    if hit is None:
        f = g.get("__file__") or ""
        hit = bool(f) and os.path.normcase(os.path.abspath(f)).startswith(_FLIGHT_DIRS)
        _module_is_flight[name] = hit
    return hit


def install(clock):
    """Patch the time module for flight-code callers; returns an uninstall function."""
    def monotonic():
        return clock.t if _is_flight(sys._getframe(1)) else _real_monotonic()

    def monotonic_ns():
        return int(round(clock.t * 1e9)) if _is_flight(sys._getframe(1)) else _real_monotonic_ns()

    def sleep(dt):
        if _is_flight(sys._getframe(1)):
            clock.sleep(dt)
        else:
            _real_sleep(dt)

    time.monotonic, time.monotonic_ns, time.sleep = monotonic, monotonic_ns, sleep

    def uninstall():
        time.monotonic, time.monotonic_ns, time.sleep = _real_monotonic, _real_monotonic_ns, _real_sleep
    return uninstall
