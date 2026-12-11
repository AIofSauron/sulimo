"""The parent's half of DET_RS_CORRECT: the airframe's motion at a camera frame's capture time,
handed to the vision worker with the frame (flight_client/rolling_shutter.py has the model).

    src = MotionHintSource(readout_s)
    src.on_imu(t, w_frd)                       # from StartSequence._on_imu, every FC IMU sample
    hint = src.hint(t_cap, est)                # rolling_shutter.MotionHint as a tuple, or None

THE RATE: the FC's own gyro (MSP_RAW_IMU, converted to FRD rad/s the way the estimator converts it),
less the ESKF's gyro bias and through its gyro scale/map, averaged over the frame's readout window
[t_cap - R/2, t_cap + R/2] by linear interpolation at five instants. A ring of the last 256 samples
(~1.3 s at the 200 Hz poll); a frame older than the ring, or a window past its newest sample by more
than 50 ms, gets no hint (the frame is then published uncorrected).

THE VELOCITY: the ESKF's world velocity now (the frame's hand-off is 25-60 ms after t_cap; the
velocity's own change over that is neglected), rotated into the body AT t_cap: the attitude now
turned back by the gyro integrated from t_cap to the newest sample. At 20x 0185's rates the body
turns up to 40 deg in 40 ms, so the attitude now would not do.

Nothing here writes the estimator; it reads `est.pose()` and the filter's bias, scale and map, the
same values the `est` log record carries.
"""
import collections
import math
import threading

import numpy as np

RING = 256
MAX_EXTRAP_S = 0.05


def _rot(w, dt):
    """exp([w dt]x) (Rodrigues, numpy: the parent does not import cv2 for this)."""
    th = math.sqrt(float(w[0]) ** 2 + float(w[1]) ** 2 + float(w[2]) ** 2) * dt
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(w, float) * dt / th
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


class MotionHintSource:
    """A ring of the FC's gyro and the hint built from it per frame."""

    def __init__(self, readout_s):
        self.readout_s = float(readout_s)
        self.lock = threading.Lock()
        self.ring = collections.deque(maxlen=RING)
        self.n_hints = self.n_none = 0

    def on_imu(self, t, w_frd):
        """One FC gyro sample, FRD rad/s as the estimator converts it (Estimator.convert)."""
        w = w_frd
        with self.lock:
            self.ring.append((float(t), np.asarray(w, float)))

    @staticmethod
    def _filter_terms(est):
        """(bias, scale, map) of the estimator's gyro correction: w = scale * (map @ w_m - bias)."""
        e = est.e
        with est.lock:
            wb = np.array(e.wb, float).reshape(3)
            gs = np.array(getattr(e, 'gyro_scale', np.ones(3)), float).reshape(-1)
            gm = getattr(e, 'gyro_map', None)
            gm = None if gm is None else np.array(gm, float).reshape(3, 3)
        if gs.size == 1:
            gs = np.full(3, float(gs[0]))
        return wb, gs, gm

    def hint(self, t_cap, est):
        """rolling_shutter.MotionHint(t_cap, omega_body, v_body, 'fc-gyro+eskf') as a tuple, or None."""
        with self.lock:
            ring = list(self.ring)
        R = self.readout_s
        if len(ring) < 2 or ring[0][0] > t_cap - R / 2 or t_cap + R / 2 > ring[-1][0] + MAX_EXTRAP_S:
            self.n_none += 1
            return None
        _p, v_world, eul, _sig = est.pose()
        wb, gs, gm = self._filter_terms(est)
        ts = np.array([r[0] for r in ring])
        W = np.array([r[1] for r in ring])
        if gm is not None:
            W = W @ gm.T
        W = gs[None, :] * (W - wb[None, :])           # the estimator's own correction, per sample
        # the readout window's mean rate
        tq = t_cap + R * np.linspace(-0.5, 0.5, 5)
        w_mean = np.array([np.mean(np.interp(tq, ts, W[:, i])) for i in range(3)])
        # the attitude at t_cap: now, turned back by the gyro from t_cap to the newest sample
        M = np.eye(3)
        i0 = int(np.searchsorted(ts, t_cap))
        t_prev = t_cap
        for i in range(i0, len(ts)):
            dt = ts[i] - t_prev
            if dt > 0.0:
                M = M @ _rot(W[i], dt)
            t_prev = ts[i]
        from aigp.rotations import euler_to_quat, quat_to_rot
        R_now = quat_to_rot(euler_to_quat(*[float(x) for x in eul]))   # body -> world (NED)
        R_cap = R_now @ M.T                            # R_now = R_cap M
        v_body = R_cap.T @ np.asarray(v_world, float).reshape(3)
        self.n_hints += 1
        return (float(t_cap), tuple(float(x) for x in w_mean), tuple(float(x) for x in v_body), "fc-gyro+eskf")
