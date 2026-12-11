"""sysid_logger.CameraCapture in C++ (native/camera and native/recording, _camera_native): stage 5
of the C++ port (docs/architecture/cpp-port-and-ros2.md). start_sequence --native-cam on flies it
in place of CameraCapture.

What moved: the GStreamer pipeline (Jetson Argus on the board, videotestsrc under --camera test),
the frame stamps taken at the `stamp` identity, the raw tap (the newest BGR frame for the
detector), the encoded pre-roll ring and the run's camera.mkv. The camera is an image source
(native/camera/image_source.hpp); the recording is the logging module's (native/recording), fed
the encoded frames, as the design splits them. What stays here: the `camera_frame` record's
publication into the session's log, and the events.

The same interface as CameraCapture, as far as start_sequence and seqlib.sources use it: start,
stop, frames, take_tap, attach_writer, detach_writer (what it returns carries frames,
preroll_frames, first_frame, errors, t0_pts, size_bytes()), t_mono_of_pts, poll_bus.

`MkvSource` is tools/replay/harness.py's Video in C++: a recorded camera.mkv by camera frame
number, scaled to the tap; the replay uses it under run.py --native-cam.

Held to the Python by onboard/test_camera_native.py. No board: the Argus pipeline is carried
over as text and has not run.
"""
import _camera_native as _n

MkvSource = _n.MkvSource
EncodedRing = _n.EncodedRing

FRAME_FIELDS = ["frame", "pts_ns", "t_handoff_s", "dt_ms", "latency_ms"]


class _Writer:
    """What close_run reads off the run's closed video (sysid_logger.VideoWriter's attributes)."""

    def __init__(self, d):
        self.path = d["path"]
        self.frames = d["frames"]
        self.preroll_frames = d["preroll_frames"]
        self.first_frame = d["first_frame"]
        self.errors = d["errors"]
        self.t0_pts = d["t0_pts"]
        self._bytes = d["bytes"]
        self.closed = True

    def size_bytes(self):
        return self._bytes


class NativeCameraCapture:
    """CameraCapture's interface over the C++ camera and recorder."""

    def __init__(self, cfg, events, preroll_s, test_source=False, record_ring=None):
        self.events = events
        self.record_ring = record_ring      # every camera_frame record, for the next run's pre-roll
        self.topic_log = None               # the open run's log, while there is one
        self.failed = None
        self.core = _n.Camera(dict(cfg), float(preroll_s), bool(test_source), self._on_frame, self._on_event)
        self.desc = self.core.desc

    # -- the streaming thread's record, and the events -------------------------------------
    def _on_frame(self, frame, pts, t_mono, t_cb, dt_ms, latency_ms):
        values = [frame, int(pts), float(t_cb), float(dt_ms), float(latency_ms)]
        ts = round(t_mono * 1e9)
        ring, log = self.record_ring, self.topic_log
        if ring is not None:
            ring.publish("camera_frame", FRAME_FIELDS, values, timestamp_ns=ts)
        if log is not None:
            log.publish("camera_frame", FRAME_FIELDS, values, timestamp_ns=ts)

    def _on_event(self, kind, detail):
        self.events.add(kind, detail)

    # -- lifecycle ---------------------------------------------------------------------------
    def start(self):
        self.core.start()

    def stop(self):
        self.detach_writer()
        self.core.stop()

    # -- per run -----------------------------------------------------------------------------
    def attach_writer(self, run_dir, t_from_mono, write_csv=False):
        self.core.attach_writer(run_dir, float(t_from_mono))

    def detach_writer(self):
        d = self.core.detach_writer()
        return None if d is None else _Writer(d)

    def t_mono_of_pts(self, pts):
        return self.core.t_mono_of_pts(int(pts))

    def take_tap(self, timeout=0.5):
        return self.core.take_tap(float(timeout))

    def poll_bus(self):
        return self.core.poll_bus()

    def flush(self, sync=False):
        pass

    # -- counters ------------------------------------------------------------------------------
    frames = property(lambda self: self.core.frames)
    encoded = property(lambda self: self.core.encoded)
    no_pts = property(lambda self: self.core.no_pts)
    tapped = property(lambda self: self.core.tapped)
    tap_dropped = property(lambda self: self.core.tap_dropped)
    base = property(lambda self: self.core.base)
    running = property(lambda self: self.core.running)
    clock_domain = property(lambda self: self.core.clock_domain)
