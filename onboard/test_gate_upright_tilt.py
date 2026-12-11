#!/usr/bin/env python3
"""--gate-upright level turns the attitude vertical through the mount's REAL tilt: the calibration file's plus the pad's
correction (METHOD 5.4), not the file's alone.

Found 2026-10-17: Gollum 0185 measured +3.49 deg on the file's -2.20 on the pad, the fusion re-tilted every sighting by it,
but the detector's `Upright.down_cv` still used the file's tilt, so every attitude-vertical fit (DET_V3_PARTIAL_UPRIGHT,
DET_V3_GRAVITY_POSE) solved with a vertical 3.49 deg wrong in pitch: V3 level on the 0185 closed-loop replay stopped at
crossing 9 (4.0 m off the path at gate 9's top frame, whose partials ranged 1.0 m short), V1pV2 level and V3 body reached 16.
With the correction in the vertical, V3 level reaches 16.

Two things are tested: the detector's `upright_for(roll, pitch, tilt_delta_rad)` (the number), and the feeder's
`CameraGateSource.sync_tilt` (the message to the worker goes out once per change, before the frame that uses it).

Run it: python onboard/test_gate_upright_tilt.py   (or under pytest; the aigp env: gate_detector needs cv2, numpy).
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (HERE, os.path.join(REPO, "flight_client"), os.path.join(HERE, "msp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import params   # noqa: E402
params.override({"DET_V2_BUDGET_MS": 0.0, "DET_GATE_UPRIGHT": "level"}, "test_gate_upright_tilt: budgets off, --gate-upright level")


def test_the_pad_correction_turns_the_vertical_through_the_real_tilt():
    """Level body, camera tilt T (up positive): the world's down in the camera frame (fwd, down) is (-sin T, cos T). The file
    says -2.20 deg; the pad measured +3.49 on it: the vertical's forward component must read -sin(+1.29 deg) = -0.02251, not
    -sin(-2.20 deg) = +0.03839."""
    import gate_detector as gd
    file_tilt = float(gd.CAMERA_TILT)
    delta = math.radians(3.49)
    old = gd.upright_for(0.0, 0.0)
    new = gd.upright_for(0.0, 0.0, delta)
    want_old, want_new = -math.sin(file_tilt), -math.sin(file_tilt + delta)
    # down_cv = (right, down, forward)
    assert abs(old.down_cv[2] - want_old) < 1e-9, "no correction: forward %.5f, expected %.5f (file tilt %.2f deg)" % (
        old.down_cv[2], want_old, math.degrees(file_tilt))
    assert abs(new.down_cv[2] - want_new) < 1e-9, "with the pad's +3.49 deg: forward %.5f, expected %.5f (without it %.5f)" % (
        new.down_cv[2], want_new, old.down_cv[2])
    assert abs(math.degrees(math.atan2(new.down_cv[2], new.down_cv[1]) - math.atan2(old.down_cv[2], old.down_cv[1])) + 3.49) < 1e-6, \
        "the two verticals differ by %.4f deg, expected 3.49" % math.degrees(
            math.atan2(old.down_cv[2], old.down_cv[1]) - math.atan2(new.down_cv[2], new.down_cv[1]))


class _Conn:
    def __init__(self):
        self.sent = []

    def send(self, m):
        self.sent.append(m)


class _Log:
    def __init__(self):
        self.events = []

    def event(self, kind, text):
        self.events.append((kind, text))


def test_the_feeder_sends_the_correction_once_per_change():
    from seqlib.sources import CameraGateSource
    s = CameraGateSource.__new__(CameraGateSource)         # no worker process: only the message path
    s.conn, s.log = _Conn(), _Log()
    value = [0.0]
    s.tilt_fn = lambda: value[0]
    s.sync_tilt()                                          # 0 is what the worker starts with: nothing to say
    assert s.conn.sent == [], "the unmeasured pad (0) must not send: %r" % (s.conn.sent,)
    value[0] = math.radians(3.49)
    s.sync_tilt()
    s.sync_tilt()
    s.sync_tilt()
    assert s.conn.sent == [("tilt", value[0])], "three frames at +3.49 deg must send ONE message, got %r" % (s.conn.sent,)
    value[0] = 0.0                                         # a refused or re-measured pad: back to the file's tilt
    s.sync_tilt()
    assert s.conn.sent == [("tilt", math.radians(3.49)), ("tilt", 0.0)], "the change back to 0 must be sent: %r" % (s.conn.sent,)
    assert len(s.log.events) == 2 and "+3.49" in s.log.events[0][1], "the console must say it once per change: %r" % (s.log.events,)


def test_no_tilt_source_means_nothing_is_sent():
    from seqlib.sources import CameraGateSource
    s = CameraGateSource.__new__(CameraGateSource)
    s.conn, s.log = _Conn(), _Log()
    s.sync_tilt()                                          # tilt_fn None: the single-gate paths, the tests' stand-ins
    assert s.conn.sent == [] and s.log.events == [], "no tilt_fn must send nothing: %r %r" % (s.conn.sent, s.log.events)


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
