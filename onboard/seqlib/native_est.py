"""start_sequence.Estimator in C++ (native/eskf/estimator.cpp, _eskf15_native.EstimatorCore):
stage 2c of the C++ port (docs/architecture/cpp-port-and-ros2.md). start_sequence --native-est on
flies it in place of start_sequence.Estimator.

What moved: the raw counts to SI and the board-to-FRD axes, the predict and the pad updates'
cadence, the `est` record every fifth sample, the recent-motion window, the FC attitude channel,
the rest window's statistics, the seed. What stays here: the lock (the sequence's threads share
it: `with est.lock`), the session clock (the predict's duration is timed with mono(), so the
replay reads 0 on its virtual clock as it does for the Python), the sleep of the rest window,
and the logging of the record. `est.e` is the filter, the stage-2a class.

Stage 2d, hard spots 1 and 2 of the design: the estimator owns its lock, and the FC poller no
longer predicts. on_imu and on_attitude only QUEUE the sample (a deque and a condition, not the
estimator's lock), and the estimator's own thread predicts. So that nothing computes a different
number, the queue is drained, in arrival order, by whoever takes the lock first -- the thread,
or any reader: `with est.lock`, pose(), motion(), the rest window, the seed, the arm, and the
on_pad write and n_pad_zupt read (the pad ZUPT decision reads on_pad sample by sample, so every
sample queued before a change must see the old value). Every read therefore sees exactly the
samples that had arrived before it, as when the poller predicted inline.

Held to start_sequence.Estimator by onboard/test_native_est.py and, with everything else, to the
regression baseline by tools/replay/run.py check --native-est.
"""
import collections
import threading
import time
import weakref

import numpy as np

import params

from aigp.estimate import Estimator as _AigpEstimator
from seqlib.clock import mono
from seqlib.consts import ACC_1G, G, GYRO_PER_DPS, PAD_UPDATE_MIN_DT

EST_FIELDS = ("px", "py", "pz", "vx", "vy", "vz", "roll_deg", "pitch_deg", "yaw_deg", "sig_p", "at_rest", "armed",
              "sig_v", "ab_x", "ab_y", "ab_z", "wb_x_dps", "wb_y_dps", "wb_z_dps")


class _DrainLock:
    """The estimator's lock: acquiring it first processes every queued input, in order."""

    def __init__(self, est):
        self._l = threading.Lock()
        self._est = weakref.ref(est)

    def acquire(self, blocking=True, timeout=-1):
        ok = self._l.acquire(blocking, timeout)
        if ok:
            est = self._est()
            if est is not None:
                est._drain()
        return ok

    def release(self):
        self._l.release()

    def locked(self):
        return self._l.locked()

    def __enter__(self):
        self.acquire()
        return True

    def __exit__(self, *exc):
        self.release()


def _estimator_thread(ref):
    """The estimator's own thread: wakes on a queued input and drains the queue under the lock."""
    while True:
        est = ref()
        if est is None or est._closed:
            return
        with est._cond:
            if not est._q and not est._closed:
                est._cond.wait(0.5)
        if est._q:
            with est.lock:
                pass
        del est


class NativeEstimator(_AigpEstimator):
    """start_sequence.Estimator's interface on the C++ EstimatorCore."""

    def __init__(self, axes, spawn_yaw_rad, log, accel_scale=None, sigma_wb0=None):
        import eskf15
        import _eskf15_native as n
        # as start_sequence.Estimator: module globals that reset() reads, before the filter exists
        if accel_scale is not None:
            eskf15.ACCEL_SCALE = np.asarray(accel_scale, float)
        if sigma_wb0 is not None:
            eskf15.SIGMA_WB0 = float(sigma_wb0)
        self.m = eskf15
        self.axes = axes
        self.e = eskf15.ESKF15(spawn_yaw=spawn_yaw_rad)
        if not getattr(self.e, "FULL", False):
            raise TypeError("NativeEstimator needs ESKF15_NATIVE_FULL (start_sequence --native-est on "
                            "sets it with --native eskf/both)")
        self._c = n.EstimatorCore(self.e, np.asarray(axes.m, float),
                                  dict(G=float(G), ACC_1G=float(ACC_1G), GYRO_PER_DPS=float(GYRO_PER_DPS),
                                       PAD_UPDATE_MIN_DT=float(PAD_UPDATE_MIN_DT),
                                       IMU_LAG_S=float(params.get("ESKF15_IMU_LAG_S")),
                                       ACC_LAG_S=float(params.get("ESKF15_ACC_LAG_S"))))
        self.log = log
        self.throttle_cmd = 0.0
        self.max_predict_ms = 0.0
        self._q = collections.deque()           # ("imu", t, acc, gyr) | ("att", t, roll_deg, pitch_deg)
        self._cond = threading.Condition(threading.Lock())
        self._closed = False
        self.lock = _DrainLock(self)
        self._thread = threading.Thread(target=_estimator_thread, args=(weakref.ref(self),), name="estimator",
                                        daemon=True)
        self._thread.start()

    def close(self):
        """Stop the estimator's thread (it also ends when the estimator is dropped)."""
        with self._cond:
            self._closed = True
            self._cond.notify()

    # ------------------------------------------------ what the sequence sets / reads --
    @property
    def on_pad(self):
        with self.lock:
            return self._c.on_pad

    @on_pad.setter
    def on_pad(self, v):
        with self.lock:                          # the samples queued before the change see the old value
            self._c.on_pad = bool(v)

    @property
    def n_pad_zupt(self):
        with self.lock:
            return self._c.n_pad_zupt

    predict_enabled = property(lambda s: s._c.predict_enabled)
    n = property(lambda s: s._c.n)
    collect_rest = property(lambda s: s._c.collect_rest)
    t_prev = property(lambda s: s._c.t_prev)

    def convert(self, acc, gyr):
        return self._c.convert(acc, gyr)

    # ------------------------------------------------------------- the inputs --
    def on_attitude(self, t, roll_deg, pitch_deg):
        """Queued: the FC poller's thread never waits on the estimator."""
        with self._cond:
            self._q.append(("att", float(t), float(roll_deg), float(pitch_deg)))
            self._cond.notify()

    def on_imu(self, t, acc, gyr):
        """Queued: the FC poller's thread never waits on the estimator."""
        with self._cond:
            self._q.append(("imu", t, tuple(acc), tuple(gyr)))
            self._cond.notify()

    def _drain(self):
        """Every queued input, in arrival order (the caller holds the lock)."""
        q = self._q
        while q:
            kind, t, x, y = q.popleft()
            try:
                if kind == "att":
                    self._c.on_attitude(t, x, y)
                    continue
                t0 = mono()
                predicted, rec = self._c.on_imu(float(t), x, y)
                if predicted:
                    self.max_predict_ms = max(self.max_predict_ms, (mono() - t0) * 1e3)
                if rec is not None:
                    self.log.pub("est", EST_FIELDS, rec, t)
            except Exception as e:           # noqa: BLE001  as the poller's decode guard: never the reader's
                try:
                    self.log.event("warn", f"estimator {kind}: {e!r}")
                except Exception:            # noqa: BLE001
                    pass

    # ------------------------------------------------------------ the outputs --
    def motion(self, window_s):
        """(max |w| deg/s, max ||a| - g| m/s2) over the last window_s, or None if no samples."""
        now = mono()
        with self.lock:
            return self._c.motion(now, float(window_s))

    def _pose_locked(self):
        return self._c.pose()

    def pose(self):
        with self.lock:
            return self._c.pose()

    # --------------------------------------------------------------- the pad --
    def rest_window(self, seconds):
        with self.lock:
            self._c.rest_begin()
        time.sleep(seconds)
        with self.lock:
            return self._c.rest_end()

    def seed(self, stats, yaw_rad):
        with self.lock:
            return self._c.seed(stats["a_mean"], stats.get("w_samples"), float(yaw_rad))

    def set_armed(self):
        with self.lock:
            self._c.set_armed()
