"""The camera tap: gate sightings from the real camera, in their own process.

Pure move out of start_sequence.py (2026-09-20).
"""
import math
import os
import threading
import time

import numpy as np

from seqlib.clock import mono

class CameraGateSource:
    """Sightings from the board's camera: CameraCapture's raw-frame tap (BGR frames
    with their capture time on the monotonic clock) through gate_hold.GateMeasurement
    -- the shipping detector, the outer-ring fit edge-refined, the opening fit when the
    ring is clipped, the hold's acceptance rules -- in a PROCESS of its own
    (vision_proc.py, 2026-09-19), so the detector's ~100 ms a frame at the 960 tap can
    stall neither the control loop nor, through the GIL, the MSP poller and the ESKF.
    This thread only feeds it: each time the worker is free it gets the NEWEST frame
    (the rest are dropped). The attitude that levels the sighting's normal is
    `attitude_fn(t)` at the frame's capture time (the FC's MSP_ATTITUDE interpolated, as
    the replay does), and the position is fused at that time through the ESKF's rewind.
    A logged t_cap less cam_dt_ms is its camera_frame record's t_mono_s, exactly."""

    # DET_RS_CORRECT: t_cap -> rolling_shutter.MotionHint tuple or None, set by the sequence after
    # construction (StartSequence.motion_at). None (the default, and always with the switch off):
    # the frame message is the five-field one it always was.
    motion_fn = None
    # --gate-upright level: () -> the pad's camera-pitch correction (rad; 0 until measured), set by the sequence
    # after construction (StartSequence._pad_tilt). It reaches the worker as a ("tilt", rad) message when it
    # changes, so the frame's vertical is turned through the mount's REAL tilt, not the file's.
    tilt_fn = None
    _tilt_sent = 0.0

    def __init__(self, camera, range_m, attitude_fn, log, min_area_px=3000.0, map_mode=False, range_max_m=None,
                 cam_dt_s=0.0, range_min_m=None, param_rows=None, walk=False):
        import gate_hold
        import vision_proc
        self.camera, self.attitude_fn, self.log = camera, attitude_fn, log
        self.cam_dt_s = float(cam_dt_s)       # the frame was really exposed this much later than its stamp
        # the parent's copy only answers the range window (flight's gate-hold checks); the
        # worker builds its own from the same arguments and does the measuring
        self.meas = gate_hold.GateMeasurement(range_m, min_area_px=min_area_px, range_min_m=range_min_m,
                                              range_max_m=range_max_m)
        # map mode: every blob through the detector's observe_all (the published
        # stream: outer and inner fits, bearing-only blobs), one frame per queue item
        self.map_mode = bool(map_mode)
        # The map path's detector is the GateDetector, built in the WORKER from the same
        # GateMeasurement arguments (vision_proc.worker). Its observe_all is the classical
        # cascade unless DET_CORNERS_V2 is set (--gate-detector anything but classical),
        # where the corner path replaces it for the frame. The learned (RTMO) alternative
        # that used to be selectable here was shelved 2026-09-19: deprecated/learned_detector/.
        self.lock = threading.Lock()
        self.queue = []
        self.n_frames = self.n_sightings = self.n_errors = 0
        self.t_last_frame = None
        self.ms_last = float("nan")
        self.running = True
        self.proc, self.conn = vision_proc.start(dict(
            range_m=float(range_m), min_area_px=float(min_area_px), map_mode=self.map_mode,
            range_min_m=self.meas.range_min_m, range_max_m=self.meas.range_max_m,
            params=list(param_rows or []), walk=bool(walk)))
        self.thread = threading.Thread(target=self._loop, name="gate-feeder", daemon=True)
        self.thread.start()

    def sync_tilt(self):
        """Tell the worker the pad's camera-pitch correction when it has changed (before the frame that uses it)."""
        tf = self.tilt_fn
        if tf is None:
            return
        tilt = float(tf())
        if tilt != self._tilt_sent:
            self.conn.send(("tilt", tilt))
            self._tilt_sent = tilt
            self.log.event("info", f"gate upright: the camera's tilt for the attitude vertical is the file's plus the "
                                   f"pad's correction, {math.degrees(tilt):+.2f} deg")

    def _take(self, msg):
        """One message from the worker; True when it means the worker is free."""
        kind = msg[0]
        if kind == "ready":
            return True
        if kind == "result":
            _, s, det_ms = msg
            self.ms_last = det_ms
            if s is None:
                # No sighting this round, and the worker is free again: DET_V2_PIPELINE's
                # first frame, whose result only comes with the next one (vision_proc).
                return True
            self.n_frames += 1
            self.t_last_frame = s[0] if self.map_mode else s.t_cap
            with self.lock:
                self.queue.append(s)
                del self.queue[:-30]
            return True
        if kind == "error":
            self.n_errors += 1
            if self.n_errors in (1, 10, 100):
                self.log.event("warn", f"gate detector: {msg[1]}")
            return True
        if kind == "event":
            self.log.event(msg[1], msg[2])
        return False

    def _loop(self):
        free = False
        try:
            while self.running:
                while self.conn.poll(0.0 if free else 0.05):
                    free = self._take(self.conn.recv()) or free
                if not self.proc.is_alive():
                    self.log.event("warn", f"gate detector process exited (code {self.proc.exitcode}): "
                                           "no more gate sightings this session")
                    return
                if not free:
                    continue
                item = self.camera.take_tap(timeout=0.5)
                if item is None:
                    continue
                _pts, t_cap, img = item
                roll, pitch, _yaw = self.attitude_fn(t_cap + self.cam_dt_s)
                self.sync_tilt()
                mf = self.motion_fn
                motion = None if mf is None else mf(t_cap + self.cam_dt_s)
                if motion is None:
                    self.conn.send(("frame", t_cap + self.cam_dt_s, roll, pitch, img.shape))
                else:
                    self.conn.send(("frame", t_cap + self.cam_dt_s, roll, pitch, img.shape, motion))
                # flat: send_bytes slices its memoryview by the first axis on a partial
                # pipe write, which on an HxWx3 view would be rows, not bytes
                self.conn.send_bytes(np.ascontiguousarray(img).reshape(-1))
                free = False
        except (EOFError, OSError, BrokenPipeError) as e:
            if self.running:
                self.log.event("warn", f"gate detector pipe: {type(e).__name__}: {e}")

    def poll(self, now, est):
        with self.lock:
            out, self.queue = self.queue, []
        self.n_sightings += sum(len(s[1]) if self.map_mode else int(s.accepted) for s in out)
        return out

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.0)        # the feeder out first: one writer on the pipe at a time
        try:
            self.conn.send(("stop",))
        except (OSError, BrokenPipeError):
            pass
        self.proc.join(timeout=2.0)
        if self.proc.is_alive():
            self.proc.terminate()
