"""The FC link in C++ (native/fc_link, the `_fc_link_native` module): the drop-ins that
`start_sequence.py --native-fc on` flies in place of msp.MSPLink and msp_rc.RCTransmitter
(seqlib.link.NativePoller is the poller's). Stage 1 of the C++ port
(docs/architecture/cpp-port-and-ros2.md).

    NativeMSPLink        msp.MSPLink on the C++ serial driver and its reader thread (every
                         call but request_batch, which only sysid_logger makes)
    NativeRCTransmitter  msp_rc.RCTransmitter: the frame, the neutralise, the clamp and the arm
                         state in C++ (TxCore); the stream is the C++ thread on a NativeMSPLink,
                         else a Python thread driving the same core (the fake FC is Python). It
                         also carries the stall guard (guard_start / guard_state / beat): the
                         sequence's second writer of the setpoint became the transmitter's own
                         check, on the transmitter's thread

Held to what flew (regression/baseline, tools/replay/run.py check --native-fc) and to the
Python it replaces (onboard/msp/test_fc_link_native.py). Build: native/build.sh fc_link.
"""
from __future__ import annotations

import threading
import time
import weakref

import msp
from msp_rc import IDX_AUX1

try:
    import _fc_link_native as _n
except ImportError as _e:                                   # pragma: no cover
    raise ImportError(
        "--native-fc on but the C++ FC link is not built for this Python: run native/build.sh "
        f"fc_link (--python PY for another interpreter). ({_e})") from _e

_n.set_exceptions(msp.MSPError, msp.MSPTimeout)

GUARD_PERIOD_S = 0.05        # the stall guard's check: StartSequence.stall_guard's time.sleep(0.05)


class NativeMSPLink(msp.MSPLink):
    """msp.MSPLink on the C++ driver (native/fc_link/serial_link.cpp): its reader thread, its
    request/reply matching and its writes. The decoding helpers (attitude, analog, box_ids,
    arm_bit, ...) are MSPLink's own over the C++ request; status() decodes in C++. The same
    exceptions: msp.MSPTimeout, msp.MSPError, OSError."""

    def __init__(self, port, baudrate=460800, timeout=0.5, use_v2=False):   # noqa: D107 (no super: no serial.Serial)
        self._c = _n.SerialLink(port, baudrate, timeout, use_v2)
        self.port, self.baudrate, self.timeout, self.use_v2 = port, baudrate, timeout, use_v2
        self._arm_bit = None
        self.late_replies = 0

    # -- lifecycle ---------------------------------------------------------------------
    def open(self):
        self._c.open()
        return self

    def close(self):
        self._c.close()

    @property
    def is_open(self):
        return self._c.is_open

    @property
    def crc_errors(self):
        return self._c.crc_errors

    @property
    def rx_frames(self):
        return self._c.rx_frames

    @property
    def generation(self):
        return self._c.generation

    @property
    def rx_alive(self):
        return self.is_open

    @property
    def reopens(self):
        return self._c.reopens

    def reopen(self, seen=None):
        """Reopen the port after a failed read or write (2026-11-18, owner: an IO error never
        ends a flight); False: it would not open. Never raises."""
        return bool(self._c.reopen(self._c.generation if seen is None else int(seen)))

    @property
    def tx_frames(self):
        return self._c.tx_frames

    # -- io ----------------------------------------------------------------------------
    def send(self, cmd, payload=b""):
        self._c.send(cmd, payload)

    def request(self, cmd, payload=b"", timeout=None, retries=2):
        return self._c.request(cmd, payload, timeout, retries)

    def request_batch(self, cmds, timeout=None):
        raise NotImplementedError("NativeMSPLink: request_batch is sysid_logger's; the sequence never batches")

    def set_raw_rc(self, channels):
        self._c.set_raw_rc([int(c) for c in channels])

    def status(self):
        """msp.MSPLink.status, decoded in C++."""
        p = self.request(msp.MSP_STATUS)
        if len(p) < 11:
            raise msp.MSPError(f"MSP_STATUS too short ({len(p)} bytes)")
        return _n.decode_status(p, self.arm_bit(), True)


def _stall_notifier(ref):
    """Reports the guard's stalls (TxCore.guard_stalls) to on_stall, every GUARD_PERIOD_S, off
    the stream's thread: StartSequence.stall_guard's warn_once ran on its own thread too."""
    seen = 0
    while True:
        tx = ref()
        if tx is None or not tx._running:
            return
        n = tx.core.guard_stalls
        if n > seen:
            seen = n
            try:
                tx._stalled()
            except Exception:                    # noqa: BLE001  a failing warning must not end the reports
                pass
        del tx
        time.sleep(GUARD_PERIOD_S)


class NativeRCTransmitter:
    """msp_rc.RCTransmitter with its logic in C++ (TxCore) and the stall guard on board.

    The safety behaviour is the original's, in the same order, except (2026-11-18, owner:
    nothing stops a flight): a failed write is counted, the port reopened with a backoff and the
    stream goes on (it used to stop, the FC failing safe); in the air (guard_state: airborne and
    open) no set_control() within command_timeout_s repeats the last frame, never the idle one
    or ARM low (on the ground it still neutralises the sticks, drops the throttle and AUX1);
    max_throttle clamps whatever is asked; close() disarms, holds, stops. The stall guard
    (guard_start): while the phase is airborne and the control loop's last tick (beat) is older
    than stall_s, every 50 ms check applies a level setpoint at the last commanded throttle
    (it was a descent) -- StartSequence.stall_guard's rule, now inside the one writer."""

    def __init__(self, link, rate_hz=100.0, channels=8, max_throttle=1.0, max_angle_cmd=1.0,
                 command_timeout_s=0.25, arm_channel=IDX_AUX1):
        self.core = _n.TxCore(float(rate_hz), int(channels), float(max_throttle), float(max_angle_cmd),
                              float(command_timeout_s), int(arm_channel))
        self.link = link
        self.rate_hz = self.core.rate_hz
        self.period = self.core.period
        self.channels = self.core.channels
        self.max_throttle = self.core.max_throttle
        self.max_angle_cmd = self.core.max_angle_cmd
        self.command_timeout_s = self.core.command_timeout_s
        self.arm_channel = self.core.arm_channel
        self._thread = None          # a Python thread (a Python link)
        self._cthread = None         # the C++ stream (a NativeMSPLink)
        self._running = False
        self._started_evt = threading.Event()
        self._guard = None           # (generation, next check) for the Python thread
        self._on_stall = None
        self.last_error = None
        self.last_error_now = None
        self.io_errors_py = 0        # the Python thread's (a Python link); the C++ stream's are _cthread's
        self.reopens_py = 0

    # -- lifecycle ---------------------------------------------------------------------
    def start(self):
        if self._thread is not None or self._cthread is not None:
            return self
        self._running = True
        if isinstance(self.link, NativeMSPLink):
            self._cthread = _n.TxThread(self.link._c, self.core)
            self._cthread.start()
        else:
            self._thread = threading.Thread(target=self._loop, name="msp-rc-tx", daemon=True)
            self._thread.start()
        return self

    def wait_until_streaming(self, timeout=2.0):
        """Block until the first frame has gone out (or the stream died)."""
        if self._cthread is not None:
            if not self._cthread.wait_until_streaming(timeout):
                raise TimeoutError("RC stream did not start")
            if self._cthread.last_error:
                self.last_error = OSError(self._cthread.last_error)
        elif not self._started_evt.wait(timeout):
            raise TimeoutError("RC stream did not start")
        if self.last_error is not None:
            raise self.last_error
        return self

    def close(self, disarm_hold_s=0.3):
        """Disarm, hold the idle frame briefly so the FC sees it, then stop the stream."""
        if self._thread is None and self._cthread is None:
            return
        self.disarm()
        deadline = time.monotonic() + disarm_hold_s
        while time.monotonic() < deadline:
            time.sleep(self.period)
        self._running = False
        if self._cthread is not None:
            self._cthread.stop()
            self._cthread = None
        else:
            self._thread.join(timeout=1.0)
            self._thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # -- commands ----------------------------------------------------------------------
    def set_control(self, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=None):
        """msp_rc.RCTransmitter.set_control: roll/pitch/yaw -1..1, throttle 0..1 clamped by
        max_throttle, aux {AUX index (1-based): microseconds}; AUX1 stays the arm state's."""
        self.core.set_control(time.monotonic(), roll, pitch, yaw, throttle, aux)

    def set_control_sane(self, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=None):
        """set_control with a non-finite stick replaced by its last valid value (2026-11-18,
        owner: nothing stops a flight); how many were replaced."""
        return self.core.set_control_sane(time.monotonic(), roll, pitch, yaw, throttle, aux)

    def set_engaged(self, engaged):
        """The C++ core reads this from guard_state (airborne and open); nothing to do here."""

    def arm(self):
        """Raise the ARM switch. Refuses (RuntimeError) unless the throttle is at minimum."""
        self.core.arm(time.monotonic())

    def disarm(self):
        self.core.disarm()

    @property
    def arm_requested(self):
        return self.core.arm_requested

    def snapshot(self):
        return self.core.snapshot()

    @property
    def frames_sent(self):
        return self.core.frames_sent

    @property
    def timeouts(self):
        return self.core.timeouts

    @property
    def air_holds(self):
        return self.core.air_holds

    @property
    def nan_replaced(self):
        return self.core.nan_replaced

    @property
    def last_throttle(self):
        return self.core.last_throttle

    @property
    def engaged(self):
        return self.core.engaged

    @property
    def io_errors(self):
        return self.io_errors_py + (self._cthread.io_errors if self._cthread is not None else 0)

    @property
    def reopens(self):
        return self.reopens_py + (self._cthread.reopens if self._cthread is not None else 0)

    # -- the stall guard ---------------------------------------------------------------
    def guard_start(self, stall_s, throttle, on_stall=None):
        """A new guard generation (the previous one ends); its first check GUARD_PERIOD_S
        from now. on_stall() is called, from a thread of its own, when checks have found the
        loop stalled: never from the stream, which a blocked warning (the GIL, the log's
        lock, the console) would otherwise hold up."""
        self._on_stall = on_stall
        self._start_notifier()
        if self._cthread is not None:
            return self._cthread.guard_start(float(stall_s), float(throttle))
        gen = self.core.guard_start(float(stall_s), float(throttle))
        self._guard = (gen, time.monotonic() + GUARD_PERIOD_S)
        return gen

    def _start_notifier(self):
        if getattr(self, "_notifier", None) is None or not self._notifier.is_alive():
            self._notifier = threading.Thread(target=_stall_notifier, args=(weakref.ref(self),),
                                              name="stall-notify", daemon=True)
            self._notifier.start()

    def guard_state(self, airborne, open_):
        """The sequencer's phase as the guard reads it: airborne, and open (a closed guard
        ends, as StartSequence.stall_guard's thread returned on DONE, WAIT_CLOSE, HANDBACK)."""
        self.core.guard_state(bool(airborne), bool(open_))

    def beat(self, tick_t):
        """The control loop's tick time (StartSequence._tick_t)."""
        self.core.beat(float(tick_t))

    def _stalled(self):
        cb = self._on_stall
        if cb is not None:
            cb()

    # -- the stream on a Python link -----------------------------------------------------
    def _reconnect(self, seen):
        """Reopen the port, backing off 50 ms .. 1 s, until it is back or the stream is stopped."""
        wait_s = 0.05
        reopen = getattr(self.link, "reopen", None)
        while self._running:
            if reopen is not None and reopen(seen):
                self.reopens_py += 1
                return
            time.sleep(wait_s)
            wait_s = min(1.0, wait_s * 2)
            seen = getattr(self.link, "generation", 0)
            if reopen is None:
                return

    def _loop(self):
        """msp_rc.RCTransmitter._loop around the C++ frame, with the guard's check."""
        next_tick = time.monotonic()
        try:
            while self._running:
                now = time.monotonic()
                g = self._guard
                if g is not None and g[1] <= now and g[1] <= next_tick:
                    r = self.core.guard_tick(g[0], now)
                    if self._guard is g:
                        nxt = g[1] + GUARD_PERIOD_S
                        self._guard = None if r < 0 else (g[0], nxt if nxt >= now else now + GUARD_PERIOD_S)
                    continue
                if next_tick <= now:
                    _stale, rc = self.core.frame(now)
                    seen = getattr(self.link, "generation", 0)
                    try:
                        self.link.set_raw_rc(rc)
                    except Exception as exc:               # noqa: BLE001  serial IO: reopen, keep streaming
                        self.io_errors_py += 1
                        self.last_error_now = exc
                        self._reconnect(seen) if isinstance(exc, OSError) else time.sleep(0.01)
                        next_tick = time.monotonic()
                        continue
                    self.last_error_now = None
                    self.core.note_sent()
                    self._started_evt.set()
                    next_tick += self.period
                    if next_tick - time.monotonic() <= 0:
                        next_tick = time.monotonic()      # we fell behind; resync, do not burst
                    continue
                wake = min(next_tick, g[1]) if g is not None else next_tick
                time.sleep(max(0.0, wake - time.monotonic()))
        except BaseException as exc:  # noqa: BLE001 - surfaced via wait_until_streaming
            self.last_error = exc
            self._started_evt.set()
            raise
        finally:
            self._running = False
