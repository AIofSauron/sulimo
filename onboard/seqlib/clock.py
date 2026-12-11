"""The session's clock, in one place.

Every timestamp on the board -- the log, the poller, the phases, the tracker's
own tick -- is time.monotonic(). It is here rather than in start_sequence.py so
the modules broken out of that file can share it without importing it back.
"""
import time


def mono():
    return time.monotonic()
