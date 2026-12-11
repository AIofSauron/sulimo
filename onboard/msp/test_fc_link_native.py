#!/usr/bin/env python3
"""The C++ FC link (native/fc_link, _fc_link_native) against the Python that flew 0185, on
random and edge inputs: the MSP codec and the decoder's byte streams, every reply decoder
(values and types, and each short reply's exception, type and message), the poller's
scheduler, and the transmitter's frame, clamps, neutralise and arm state, driven through the
real RCTransmitter._loop. Stage 1 of the C++ port (docs/architecture/cpp-port-and-ros2.md);
the replay (tools/replay/run.py check --native-fc) holds the whole link to the baseline.

    python3 onboard/msp/test_fc_link_native.py        (or pytest)

Linux / WSL with the module built (native/build.sh fc_link); skips elsewhere.
"""
import math
import os
import random
import struct
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ONBOARD = os.path.dirname(HERE)
for _p in (HERE, ONBOARD, os.path.join(os.path.dirname(ONBOARD), "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import _fc_link_native as N
    import serial  # noqa: F401  (msp.py imports it)
except ImportError as e:                                 # pragma: no cover
    N = None
    SKIP = f"_fc_link_native not importable here ({e}); native/build.sh fc_link"
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(SKIP, allow_module_level=True)

if N is not None:
    import fc_link_native                                # noqa: F401  (MSPError / MSPTimeout for N)
    import msp
    import msp_rc
    from seqlib import link as L

R = random.Random(20260926)


def same(a, b):
    """Equal values of equal types, floats bit for bit, recursively."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return a == b and math.copysign(1, a) == math.copysign(1, b) or (a != a and b != b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def outcome(f, *a):
    """(True, value) or (False, (exception type, message))."""
    try:
        return True, f(*a)
    except Exception as e:                               # noqa: BLE001
        return False, (type(e), str(e))


def rand_bytes(n):
    return bytes(R.randrange(256) for _ in range(n))


# ------------------------------------------------------------------- the codec -------
def test_codec():
    for _ in range(2000):
        p = rand_bytes(R.choice([0, 1, 2, 5, 18, 64, 255, 256, 300]))
        cmd = R.randrange(256)
        assert N.crc8_dvb_s2(p) == msp.crc8_dvb_s2(p)
        assert same(outcome(N.encode_v1, cmd, p), outcome(msp.encode_v1, cmd, p))
        cmd2 = R.randrange(65536)
        assert N.encode_v2(cmd2, p) == msp.encode_v2(cmd2, p)


def reply(cmd, payload, v2=False, direction=b">", corrupt=False):
    if v2:
        body = struct.pack("<BHH", 0, cmd, len(payload)) + payload
        f = b"$X" + direction + body + bytes((msp.crc8_dvb_s2(body),))
    else:
        body = bytes((len(payload), cmd)) + payload
        c = 0
        for b in body:
            c ^= b
        f = b"$M" + direction + body + bytes((c,))
    if corrupt:
        f = f[:-1] + bytes((f[-1] ^ 0x5A,))
    return f


def test_decoder_streams():
    """Random streams of frames, junk, rejections and bad checksums, cut at random: the same
    frames out of every feed, the same crc count, the same bytes left waiting."""
    for trial in range(300):
        parts = []
        for _ in range(R.randrange(1, 30)):
            k = R.random()
            if k < 0.6:
                parts.append(reply(R.randrange(256), rand_bytes(R.randrange(0, 40)), v2=R.random() < 0.3,
                                   direction=b"!" if R.random() < 0.1 else b">", corrupt=R.random() < 0.1))
            elif k < 0.8:
                parts.append(rand_bytes(R.randrange(1, 8)))
            elif k < 0.9:
                parts.append(b"$" + rand_bytes(R.randrange(0, 4)))      # a false start
            else:
                parts.append(b"$M<" + rand_bytes(3))                    # a request, echoed
        stream = b"".join(parts)
        py, cc = msp._Decoder(), N.Decoder()
        i = 0
        while i < len(stream):
            n = R.choice([1, 2, 3, 7, 64, 1000])
            chunk = stream[i:i + n]
            i += n
            a = py.feed(chunk)
            b = [tuple(f) for f in cc.feed(chunk)]
            assert a == b, (trial, i, a, b)
            assert py.crc_errors == cc.crc_errors
            assert len(py._buf) == cc.buffered
        assert py.feed(b"") == [] and cc.feed(b"") == []                # a feed leaves nothing behind it


def test_junk_costs_no_good_reply():
    """The FC's good replies come out of the feed they complete in, whatever junk came before them."""
    good = reply(108, b"\x01\x02") + reply(102, bytes(range(18)))
    want = [(108, b"\x01\x02", True), (102, bytes(range(18)), True)]
    inside = bytearray(reply(200, good))
    inside[-1] ^= 0xFF
    for name, junk, crc in (
            ("a v2 header with a size of 65535", b"$X>\x00f\x00\xff\xff", 0),
            ("a v2 header with a size of 513", b"$X>\x00f\x00\x01\x02", 0),
            ("a stray $", b"$", 0),
            ("a request, echoed", b"$M<\x00ee", 0),
            ("an unknown protocol", b"$Q>", 0),
            ("a bad checksum", reply(108, b"\x01", corrupt=True), 1)):
        for cls in (msp._Decoder, N.Decoder):
            d = cls()
            assert [tuple(f) for f in d.feed(junk + good)] == want, (name, cls)
            assert d.crc_errors == crc, (name, cls, d.crc_errors)
    for cls in (msp._Decoder, N.Decoder):                               # good replies in a bad frame's window
        d = cls()
        assert [tuple(f) for f in d.feed(bytes(inside))] == want and d.crc_errors == 1, cls
    for cls in (msp._Decoder, N.Decoder):                               # the longest v2 reply taken
        assert [tuple(f) for f in cls().feed(reply(300, bytes(512), v2=True))] == [(300, bytes(512), True)], cls


# ------------------------------------------------------------------- the decoders ----
class _Log:
    def __init__(self):
        self.rows = []

    def pub(self, topic, fields, values, t):
        self.rows.append((topic, tuple(fields), tuple(values), t))

    def event(self, kind, text):
        self.rows.append(("event", kind, text))


def _poller(cls):
    p = cls(link=None, on_imu=lambda *a: None, log=_Log())
    p.on_imu = lambda t, a, g: p.log.rows.append(("on_imu", t, a, g))
    p.on_att = lambda t, r, q: p.log.rows.append(("on_att", t, r, q))
    return p


def test_decoders():
    """Poller._handle (the flown Python) and NativePoller._handle on the same replies: the
    same records published, the same values kept in .last, the same errors."""
    status_tail = lambda: (struct.pack("<HH", R.randrange(65536), 0) + bytes([R.randrange(4)])
                           + rand_bytes(R.randrange(0, 4)) + bytes([26]) + rand_bytes(4) + bytes([0]))
    for trial in range(4000):
        name = R.choice(["imu", "attitude", "altitude", "status", "rc", "battery"])
        n = R.choice([0, 1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 17, 18, 20, 22, 32])
        p = rand_bytes(n)
        if name == "status" and R.random() < 0.5:
            p = rand_bytes(11) + status_tail()[:R.randrange(0, 20)]
        arm_bit = R.choice([None, 0, 1, 3, 31, 35])
        py, cc = _poller(L.Poller), _poller(L.NativePoller)
        py._arm_bit = cc._arm_bit = arm_bit
        t, t_sent = R.uniform(0, 1e4), R.uniform(0, 1e4)
        a = outcome(py._handle, name, p, t, t_sent)
        b = outcome(cc._handle, name, p, t, t_sent)
        assert same(a, b), (trial, name, p.hex(), a, b)
        assert same(py.log.rows, cc.log.rows), (trial, name, p.hex(), py.log.rows, cc.log.rows)
        assert same(py.last, cc.last), (trial, name, p.hex(), py.last, cc.last)
        assert list(py.att_hist) == list(cc.att_hist) and py.imu_n == cc.imu_n


def test_status_full():
    """msp.MSPLink.status's dict (the probe's), decoded in C++."""
    for _ in range(2000):
        p = rand_bytes(R.randrange(11, 30))
        arm_bit = R.randrange(0, 33)
        link = msp.MSPLink.__new__(msp.MSPLink)
        link.request = lambda cmd, *a, **k: p
        link._arm_bit = arm_bit
        assert same(msp.MSPLink.status(link), N.decode_status(p, arm_bit, True)), p.hex()


# ------------------------------------------------------------------- the scheduler ---
def test_scheduler():
    """Poller._pick and the C++ PollSched from the same rates over the same times: the same
    picks, the same next-due times, bit for bit."""
    for trial in range(300):
        hz = {k: R.choice([0, 0.5, 1, 2, 5, 10, 50, 200, 333.3, 1000]) for k in L.Poller.CMDS}
        hz["imu"] = R.choice([0, 200, 500])
        py = L.Poller(link=None, on_imu=None, log=None, poll_hz=hz)
        cc = L.NativePoller(link=None, on_imu=None, log=None, poll_hz=hz)
        now = R.uniform(0, 100)
        for _ in range(400):
            now += R.choice([0.0, 1e-4, 1e-3, 1e-3, 0.004, 0.02, 0.5])
            a, b = py._pick(now), cc._pick(now)
            assert same(a, b), (trial, now, a, b)
            assert same(dict(py.next_due), cc.next_due)


# ------------------------------------------------------------------- the transmitter
class _Clock:
    t = 0.0


class _OneFrame:
    """A link for RCTransmitter._loop: takes one frame, then stops the loop."""

    def __init__(self):
        self.tx, self.frames = None, []

    def set_raw_rc(self, rc):
        self.frames.append(list(rc))
        self.tx._running = False


def _python_tx(clock, **kw):
    """The flown msp_rc.RCTransmitter, on a clock the test sets; each frame is one pass of
    its own _loop."""
    fake_time = types.SimpleNamespace(monotonic=lambda: clock.t, sleep=lambda s: None)
    msp_rc.time = fake_time
    link = _OneFrame()
    tx = msp_rc.RCTransmitter(link, **kw)
    link.tx = tx

    def frame():
        tx._running = True
        tx._loop()
        return link.frames[-1]
    return tx, frame


def test_transmitter():
    """The same operations, in the same order at the same times, on the flown RCTransmitter
    and on TxCore: every frame, every error, the timeouts and the arm state."""
    real_time = msp_rc.time
    try:
        for trial in range(400):
            kw = dict(rate_hz=R.choice([50, 100, 250]), channels=R.choice([5, 8, 12]),
                      max_throttle=R.choice([0.2, 0.35, 0.6, 1.0, 1.5, -0.1]),
                      max_angle_cmd=R.choice([0.3, 0.5, 0.77, 1.0, 1.2]),
                      command_timeout_s=R.choice([0.05, 0.25, 2.0]))
            clock = _Clock()
            clock.t = R.choice([0.0, 5.0, 1234.5])
            py, py_frame = _python_tx(clock, **kw)
            cc = N.TxCore(float(kw["rate_hz"]), kw["channels"], float(kw["max_throttle"]),
                          float(kw["max_angle_cmd"]), float(kw["command_timeout_s"]), msp_rc.IDX_AUX1)
            for _ in range(200):
                clock.t += R.choice([0.0, 0.001, 0.01, 0.01, 0.05, 0.3, 3.0])
                op = R.random()
                if op < 0.45:
                    vals = [R.choice([0.0, 1.0, -1.0, 0.5, -0.5, 0.25, 0.125, 2.0, -3.0, 0.3337, 0.999,
                                      0.0005, 0.001, -0.001, R.uniform(-1.2, 1.2), float("nan"), float("inf")])
                            for _ in range(4)]
                    if R.random() < 0.9:
                        vals = [v if v == v else 0.1 for v in vals]      # most commands are numbers
                    aux = R.choice([None, {}, {2: 1800}, {1: 2000, 3: 1200.7}, {5: 999}, {9: 1500}, {2: 2500.9}])
                    a = outcome(py.set_control, *vals, aux)
                    b = outcome(cc.set_control, clock.t, *vals, aux)
                elif op < 0.55:
                    a, b = outcome(py.arm), outcome(cc.arm, clock.t)
                elif op < 0.6:
                    a, b = outcome(py.disarm), outcome(cc.disarm)
                else:
                    a = (True, py_frame())
                    stale, rc = cc.frame(clock.t)
                    cc.note_sent()
                    b = (True, rc)
                assert same(a, b), (trial, kw, a, b)
                assert py.snapshot() == cc.snapshot() and py.arm_requested == cc.arm_requested
                assert py.timeouts == cc.timeouts
    finally:
        msp_rc.time = real_time


def test_transmitter_errors():
    for ch in (0, 4):
        a = outcome(msp_rc.RCTransmitter, None, 100.0, ch)
        b = outcome(N.TxCore, 100.0, ch, 1.0, 1.0, 0.25, 4)
        assert same(a[1], b[1]), (a, b)


def test_guard():
    """StartSequence.stall_guard's rule (the harness's start_stall_guard tick, which made the
    baseline): ended by a new generation or a closing phase; while airborne, a loop whose tick
    is older than stall_s gets set_control(0, 0, 0, max(idle, hover - 0.05))."""
    cc = N.TxCore(100.0, 8, 0.8, 1.0, 2.0, 4)
    cc.beat(10.0)
    cc.guard_state(False, True)
    g1 = cc.guard_start(0.3, 0.33)
    assert cc.guard_tick(g1, 11.0) == 0                   # on the ground: nothing
    cc.guard_state(True, True)
    assert cc.guard_tick(g1, 10.29) == 0                  # not yet older than stall_s
    assert cc.guard_tick(g1, 10.31) == 1 and cc.snapshot()[:4] == [1500, 1500, 1330, 1500]
    g2 = cc.guard_start(0.3, 0.33)
    assert cc.guard_tick(g1, 11.0) == -1                  # the old generation has ended
    assert cc.guard_tick(g2, 11.0) == 1
    cc.guard_state(False, False)                          # HANDBACK
    assert cc.guard_tick(g2, 12.0) == -1


# ------------------------------------------------------- nothing stops a flight (owner, 2026-11-18)
def test_air_hold():
    """A command gap in the air repeats the last valid frame (throttle, sticks, ARM high), never
    the idle frame; on the ground the gap still neutralises. C++ TxCore and the Python twin."""
    cc = N.TxCore(100.0, 8, 1.0, 1.0, 0.25, 4)
    cc.set_control(0.5, 0.0, 0.0, 0.0, 0.0)
    cc.arm(0.5)
    cc.set_control(1.0, 0.2, -0.3, 0.1, 0.45)
    # on the ground: the old rule, the idle frame and ARM low
    stale, rc = cc.frame(1.3)
    assert stale and rc[2] == 1000 and rc[4] == 1000 and cc.air_holds == 0, rc
    cc.set_control(1.4, 0.0, 0.0, 0.0, 0.0)
    cc.arm(1.4)
    cc.set_control(1.5, 0.2, -0.3, 0.1, 0.45)
    cc.guard_state(True, True)                           # airborne
    good = cc.snapshot()
    stale, rc = cc.frame(1.8)                            # 0.3 s without a command, over the 0.25 s timeout
    assert stale and cc.air_holds == 1
    assert rc[:4] == good[:4] and rc[2] == 1450, rc      # sticks and throttle as they were, not minimum
    assert rc[4] == 1800, rc                             # ARM stays high
    for k in range(50):                                  # and on, for as long as the gap lasts
        stale, rc = cc.frame(1.8 + 0.01 * k)
        assert rc[2] == 1450 and rc[4] == 1800
    # the stall guard: level sticks at the LAST COMMANDED throttle, not a descent
    cc.beat(0.0)
    g = cc.guard_start(0.3, 0.33)
    assert cc.guard_tick(g, 5.0) == 1
    assert cc.snapshot()[:4] == [1500, 1500, 1450, 1500], cc.snapshot()
    # a closed phase (HANDBACK / DONE): the idle rule again
    cc.guard_state(False, False)
    stale, rc = cc.frame(30.0)
    assert stale and rc[2] == 1000 and rc[4] == 1000

    # the Python twin (msp_rc.RCTransmitter, the `engaged` flag the sequence sets from its phase)
    real_time = msp_rc.time
    try:
        clock = _Clock()
        clock.t = 10.0
        py, py_frame = _python_tx(clock, rate_hz=100, command_timeout_s=0.25)
        py.set_control(0.0, 0.0, 0.0, 0.0)
        py.arm()
        py.set_control(0.2, -0.3, 0.1, 0.45)
        py.set_engaged(True)
        clock.t += 0.3
        rc = py_frame()
        assert rc[2] == 1450 and rc[4] == 1800 and py.air_holds == 1, rc
        py.set_engaged(False)
        clock.t += 0.3
        rc = py_frame()
        assert rc[2] == 1000 and rc[4] == 1000, rc
    finally:
        msp_rc.time = real_time


def test_nan_sticks_use_last_valid():
    cc = N.TxCore(100.0, 8, 1.0, 1.0, 0.25, 4)
    cc.set_control(1.0, 0.0, 0.0, 0.0, 0.0)
    cc.set_control(1.0, 0.2, -0.3, 0.1, 0.45)
    n = cc.set_control_sane(1.01, float("nan"), 0.4, float("inf"), float("nan"))
    assert n == 3 and cc.nan_replaced == 3
    snap = cc.snapshot()
    # roll kept (0.2), pitch new (0.4), yaw kept (0.1), throttle kept (0.45)
    assert snap[0] == 1600 and snap[1] == 1700 and snap[3] == 1550 and snap[2] == 1450, snap
    py = msp_rc.RCTransmitter(types.SimpleNamespace(), rate_hz=100)
    py.set_control(0.2, -0.3, 0.1, 0.45)
    assert py.set_control_sane(float("nan"), 0.4, float("nan"), 0.5) == 2
    assert py.snapshot()[0] == 1600 and py.snapshot()[3] == 1550, py.snapshot()


class _FakeFC:
    """A fake FC on a TCP port the C++ link can reopen: answers every request with a reply of 20
    zero bytes, rejects the next `reject` requests (a "!" reply), and drops the connection on
    demand."""

    def __init__(self):
        import socket
        import threading
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.reject, self.drop, self.rc_frames, self.accepted = 0, False, 0, 0
        self.conn = None
        self.stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        import threading
        self.srv.settimeout(0.1)
        while not self.stop:
            try:
                c, _ = self.srv.accept()
            except OSError:
                continue
            self.accepted += 1
            self.conn = c
            threading.Thread(target=self._serve, args=(c,), daemon=True).start()

    def _serve(self, c):
        buf = bytearray()
        c.settimeout(0.05)
        while not self.stop and c is self.conn:
            if self.drop:
                self.drop = False
                c.sendall(b"$X>\x00f\x00\x00\x02")     # half a frame: its 512 bytes never come
                break
            try:
                data = c.recv(4096)
            except OSError:
                continue
            if not data:
                break
            buf.extend(data)
            while len(buf) >= 6 and buf[0] == 0x24:
                size, cmd = buf[3], buf[4]
                if len(buf) < 6 + size:
                    break
                del buf[:6 + size]
                if cmd == 200:                           # MSP_SET_RAW_RC: counted, not answered
                    self.rc_frames += 1
                    continue
                if self.reject > 0:
                    self.reject -= 1
                    body, mark = bytes((0, cmd)), b"$M!"
                else:
                    body, mark = bytes((20, cmd)) + bytes(20), b"$M>"
                crc = 0
                for b in body:
                    crc ^= b
                try:
                    c.sendall(mark + body + bytes((crc,)))
                except OSError:
                    break
        try:
            c.close()
        except OSError:
            pass

    def close(self):
        self.stop = True
        self.srv.close()


def _wait(cond, timeout=6.0):
    import time as _t
    end = _t.monotonic() + timeout
    while _t.monotonic() < end:
        if cond():
            return True
        _t.sleep(0.02)
    return cond()


def test_serial_errors_never_kill():
    """A rejected request (MspError) is counted and polling goes on; a dropped connection (an IO
    error) is reopened with a backoff and both the poller and the RC stream go on. Nothing sets a
    fatal error: the loops stay running."""
    fc = _FakeFC()
    link = N.SerialLink(f"tcp:127.0.0.1:{fc.port}", 115200, 0.5, False)
    link.open()
    sched = N.PollSched([("attitude", 108)], [50.0], True)
    poll = N.PollThread(link, sched, 0.05)
    core = N.TxCore(100.0, 8, 1.0, 1.0, 0.25, 4)
    core.set_control(0.0, 0.0, 0.0, 0.0, 0.0)
    tx = N.TxThread(link, core)
    try:
        poll.start()
        tx.start()
        assert tx.wait_until_streaming(2.0)
        assert _wait(lambda: poll.ticks > 20)
        # 1. the FC rejects three requests: counted, no stop
        fc.reject = 3
        assert _wait(lambda: poll.msp_errors >= 3), poll.msp_errors
        t0 = poll.ticks
        assert _wait(lambda: poll.ticks > t0 + 20) and poll.running
        assert _wait(lambda: poll.error == "")           # cleared by the next good reply
        # 2. the connection drops: an IO error; the port is reopened and everything goes on
        t0, f0 = poll.ticks, fc.rc_frames
        fc.drop = True
        assert _wait(lambda: fc.accepted >= 2, 10.0), fc.accepted
        assert _wait(lambda: link.reopens >= 1)
        assert _wait(lambda: poll.ticks > t0 + 20, 10.0), (poll.ticks, t0)
        assert _wait(lambda: fc.rc_frames > f0 + 20, 10.0), (fc.rc_frames, f0)
        assert poll.running and link.is_open
        assert link.crc_errors == 0, link.crc_errors     # the new port's bytes did not go into the old port's frame
    finally:
        tx.stop()
        poll.stop()
        link.close()
        fc.close()


def test_python_poller_and_transmitter_survive():
    """The Python twins: seqlib.link.Poller and msp_rc.RCTransmitter count an MSPError and an
    OSError, reopen the link (with a backoff), and keep going; neither sets the fatal `error`."""
    import time as _t

    class Link:
        generation = 0
        rx_alive = True

        def __init__(self):
            self.script = ["ok", "msp", "ok", "io", "ok"]
            self.i = 0
            self.reopened = 0
            self.rc = 0
            self.rc_fail = 1

        def arm_bit(self):
            return 0

        def request(self, cmd, payload=b"", timeout=None, retries=2):
            what = self.script[self.i % len(self.script)]
            self.i += 1
            if what == "msp":
                raise msp.MSPError("rejected")
            if what == "io":
                raise OSError("port gone")
            _t.sleep(0.001)
            return bytes(20)

        def reopen(self, seen=None):
            self.reopened += 1
            self.generation += 1
            return True

        def set_raw_rc(self, ch):
            if self.rc_fail:
                self.rc_fail -= 1
                raise OSError("write failed")
            self.rc += 1

    link = Link()
    log = types.SimpleNamespace(event=lambda *a: None)
    poll = L.Poller(link, lambda *a: None, log, reply_timeout=0.05,
                    poll_hz={"imu": 200.0, "attitude": 0, "altitude": 0, "status": 0, "rc": 0, "battery": 0})
    poll._handle = lambda *a: None
    poll.start()
    assert _wait(lambda: poll.ticks > 20 and poll.msp_errors >= 1 and poll.io_errors >= 1)
    poll.stop()
    assert poll.error is None and link.reopened >= 1 and poll.reopens >= 1
    tx = msp_rc.RCTransmitter(link, rate_hz=200)
    tx.start()
    assert _wait(lambda: link.rc > 10)
    tx.close(disarm_hold_s=0.0)
    assert tx.io_errors == 1 and tx.reopens == 1 and tx.last_error is None

def main():
    if N is None:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for name, f in sorted(globals().items()):
        if name.startswith("test_") and callable(f):
            try:
                f()
                print("PASS", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, str(e)[:2000])
    print("ALL PASS" if not fails else f"{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
