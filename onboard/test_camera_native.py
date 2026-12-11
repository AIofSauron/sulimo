#!/usr/bin/env python3
"""Stage 5 of the C++ port: the camera module in C++ (native/camera, native/recording,
_camera_native; the face seqlib.native_cam) against the Python that flew 0185:
sysid_logger.CameraCapture, EncodedRing and VideoWriter, and the replay's Video.

    python3 -s onboard/test_camera_native.py [--flightlogs DIR]

  * the tap's pipeline text (with_tap) is the Python's, character for character;
  * the encoded pre-roll ring keeps and returns the same frames after every add;
  * MkvSource returns the pixels tools/replay/harness.py's Video returns, frame for frame, at the
    file's size and scaled to the tap, on a file made here and (when local.yaml or --flightlogs
    names the flight logs) on 0185's camera.mkv; its frame stamps are the replay's;
  * the live camera on the test source (videotestsrc: no board is needed): both run the same
    seconds, stamp every frame on the monotonic clock with the same record, hand out the same
    tap, and leave a camera.mkv with a pre-roll that decodes to the frames they counted. Two live
    runs cannot be compared number for number; the test holds the C++ to the same properties the
    Python shows;
  * the C++ camera alone: a stream that ended is started again, and the frame numbers, the times and
    the open camera.mkv go on.

Linux / WSL with native/build.sh camera and GStreamer's base/good/ugly plugins; skips otherwise.
"""
import argparse
import os
import random
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client"), os.path.join(REPO, "tools"),
           os.path.join(REPO, "tools", "replay")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FLIGHTLOGS = None           # --flightlogs (script) or local.yaml

try:
    import numpy as np  # noqa: E402
    import _camera_native as n  # noqa: E402
    from seqlib import native_cam  # noqa: E402
    import sysid_logger as slog  # noqa: E402
    import gi  # noqa: E402
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst  # noqa: E402
    Gst.init(None)
    SKIP = None
except (ImportError, ValueError) as e:
    SKIP = str(e)
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"native module or GStreamer not available: {SKIP}", allow_module_level=True)


def raised(fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return type(e).__name__, str(e)
    return None


def test_with_tap():
    C = slog.CameraCapture
    for tmpl in (C.DEFAULT_PIPELINE, C.TEST_PIPELINE_H264, C.TEST_PIPELINE_JPEG):
        for w, h in ((0, 0), (960, 540), (640, 360)):
            for test in (False, True):
                assert n.with_tap(tmpl, w, h, test) == C.with_tap(tmpl, w, h, test), (tmpl[:20], w, test)
    a = raised(lambda: C.with_tap("videotestsrc ! fakesink", 0, 0, True))
    b = raised(lambda: n.with_tap("videotestsrc ! fakesink", 0, 0, True))
    assert a == b and a[0] == "RuntimeError", (a, b)


def test_encoded_ring():
    n_adds = 0
    for seed in range(40):
        rng = random.Random(seed)
        horizon = rng.choice([0.2, 1.0, 3.5])
        rp, rc = slog.EncodedRing(horizon), n.EncodedRing(horizon)
        pts = rng.randrange(10 ** 9)
        gop = rng.choice([1, 5, 30, 1000])
        for k in range(rng.randrange(50, 400)):
            pts += rng.choice([33_333_333, 33_000_000, 66_666_666, 1_000_000, 0])
            key = (k % gop == 0) if rng.random() < 0.95 else rng.random() < 0.5
            dts = None if rng.random() < 0.7 else pts - rng.randrange(40_000_000)
            dur = None if rng.random() < 0.3 else 33_333_333
            item = (pts, dts, dur, key, bytes(rng.getrandbits(8) for _ in range(rng.randrange(0, 60))), k)
            rp.add(item)
            rc.add(item)
            n_adds += 1
            assert list(rp.items) == rc.items, (seed, k)
            assert rp.bytes == rc.bytes, (seed, k)
            if k % 7 == 0:
                q = pts - rng.randrange(-10 ** 8, int(2 * horizon * 1e9))
                assert rp.from_pts(q) == rc.from_pts(q), (seed, k, q)
    assert n_adds > 4000


def make_mkv(path, frames=75, width=320, height=180):
    """A short H.264 (or MJPEG) Matroska file from the test source."""
    enc = ("x264enc key-int-max=15 tune=zerolatency speed-preset=ultrafast ! h264parse"
           if Gst.ElementFactory.find("x264enc") else "jpegenc")
    p = Gst.parse_launch(f"videotestsrc num-buffers={frames} pattern=ball ! "
                         f"video/x-raw,format=I420,width={width},height={height},framerate=30/1 ! {enc} ! "
                         f"matroskamux ! filesink location={path}")
    p.set_state(Gst.State.PLAYING)
    msg = p.get_bus().timed_pop_filtered(30 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    p.set_state(Gst.State.NULL)
    assert msg is not None and msg.type == Gst.MessageType.EOS, "could not make the test video"


def same_frames(path, first, asks, tap):
    import harness
    a, b = harness.Video(path, first), native_cam.MkvSource(path, first)
    a.tap_width(tap)
    b.tap_width(tap)
    got = 0
    for k in asks:
        fa, fb = a.frame(k), b.frame(k)
        assert (fa is None) == (fb is None), (k, tap)
        if fa is None:
            continue
        assert fa.shape == fb.shape and fa.dtype == fb.dtype == np.uint8, (k, fa.shape, fb.shape)
        assert np.array_equal(fa, fb), (k, tap, int(np.abs(fa.astype(int) - fb.astype(int)).max()))
        got += 1
    assert a.n_decoded == b.n_decoded == got
    return got


def test_mkv_source():
    import harness
    tmp = tempfile.mkdtemp(prefix="camera_native_")
    try:
        path = os.path.join(tmp, "camera.mkv")
        make_mkv(path)
        n_cmp = 0
        for tap in (0, 160, 96):
            n_cmp += same_frames(path, 30, list(range(30, 105)), tap)               # every frame
            n_cmp += same_frames(path, 30, [30, 31, 35, 36, 50, 99, 104, 105, 110, 200], tap)   # skips, past the end
            n_cmp += same_frames(path, 0, [3, 4, 20, 74, 75], tap)
        assert n_cmp > 200, n_cmp
        # a frame behind one already read: the same refusal
        a, b = harness.Video(path, 30), native_cam.MkvSource(path, 30)
        a.frame(40), b.frame(40)
        ra, rb = raised(lambda: a.frame(35)), raised(lambda: b.frame(35))
        assert ra == rb and ra[0] == "RuntimeError", (ra, rb)
        assert raised(lambda: native_cam.MkvSource(os.path.join(tmp, "none.mkv"), 0)) is not None
        return n_cmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def flightlogs():
    try:
        import localcfg
        return os.path.expanduser(localcfg.flightlogs(FLIGHTLOGS))
    except (ImportError, SystemExit, OSError):
        return None


def test_recorded_run():
    """0185's camera.mkv: the pixels the replay feeds its detector, and the frame stamps."""
    import harness
    root = flightlogs()
    run = os.path.join(root or "", "gollum", "0185_auto")
    if not root or not os.path.exists(os.path.join(run, "camera.mkv")):
        if "pytest" in sys.modules:
            import pytest
            pytest.skip("no flight logs at hand (local.yaml `flightlogs:` or --flightlogs)")
        return None
    path = os.path.join(run, "camera.mkv")
    got = same_frames(path, 30, list(range(30, 150)) + [200, 201, 260, 400, 401], 960)
    got += same_frames(path, 30, [30, 45, 46, 120], 0)
    _inputs, frames = harness.read_inputs(os.path.join(run, "flight.aigplog"))
    assert native_cam.MkvSource.stamps_from_log(os.path.join(run, "flight.aigplog")) == frames
    assert len(frames) > 1000
    return got


class Recorder:
    """The session's log and events, as the camera sees them."""

    def __init__(self):
        self.records, self.events = [], []

    def publish(self, topic, fields, values, timestamp_ns=None):
        self.records.append((topic, tuple(fields), tuple(values), timestamp_ns))
        return True

    def add(self, event, detail="", t=None):
        self.events.append((event, detail))


CFG = dict(slog.DEFAULTS["camera"], width=320, height=240, fps=30, bitrate_kbps=500, tap=True, tap_width=160) \
    if SKIP is None else {}


def live(cls, tmp, who):
    """One live run on the test source: 1.2 s, a run opened 0.6 s back, 1.2 s more, closed."""
    rec = Recorder()
    cam = cls(dict(CFG), rec, 2.0, test_source=True, record_ring=rec)
    out = {"desc": cam.desc}
    t0 = time.monotonic()
    cam.start()
    taps = []
    while time.monotonic() - t0 < 1.2:
        item = cam.take_tap(timeout=0.2)
        if item is not None:
            taps.append(item)
    assert cam.poll_bus() is not False, rec.events
    run_dir = os.path.join(tmp, who)
    os.makedirs(run_dir)
    t_attach = time.monotonic()
    cam.attach_writer(run_dir, t_attach - 0.6)
    while time.monotonic() - t_attach < 1.2:
        item = cam.take_tap(timeout=0.2)
        if item is not None:
            taps.append(item)
    out["frames_at_detach"] = cam.frames
    w = cam.detach_writer()
    out["again"] = cam.detach_writer()
    out["t0_mono"] = None if w.t0_pts is None else cam.t_mono_of_pts(w.t0_pts)
    out["t_attach"] = t_attach
    cam.stop()
    out.update(seconds=time.monotonic() - t0, frames=cam.frames, taps=taps, writer=w, records=list(rec.records),
               events=list(rec.events), tapped=cam.tapped, run_dir=run_dir)
    return out


def check_live(o, who):
    import cv2
    fps, secs = CFG["fps"], o["seconds"]
    assert o["frames"] >= 0.7 * fps * 2.4 and o["frames"] <= fps * secs + 5, (who, o["frames"], secs)
    kinds = [k for k, _ in o["events"]]
    assert kinds == ["camera_started", "camera_stopped"], (who, o["events"])
    assert o["events"][0][1].startswith("clock=monotonic base_ns="), (who, o["events"][0])
    assert o["events"][1][1] == f"{o['frames']} frames", (who, o["events"][1])
    # the camera_frame record: the declared schema, one per frame, on the monotonic clock
    recs = o["records"]
    assert len(recs) == o["frames"], (who, len(recs), o["frames"])
    for i, (topic, fields, values, ts) in enumerate(recs):
        assert topic == "camera_frame" and fields == ("frame", "pts_ns", "t_handoff_s", "dt_ms", "latency_ms"), who
        assert [type(v) for v in values] == [int, int, float, float, float], (who, values)
        assert values[0] == i and isinstance(ts, int), (who, i, values)
    t_first, t_last = recs[0][3] / 1e9, recs[-1][3] / 1e9
    now = time.monotonic()
    assert now - 60 < t_first < t_last < now, (who, t_first, t_last, now)
    dts = sorted(v[3] for _, _, v, _ in recs[1:])
    assert 25.0 < dts[len(dts) // 2] < 42.0, (who, dts[len(dts) // 2])
    assert all(abs(v[4]) < 1500.0 for _, _, v, _ in recs), who                     # latency_ms: handoff - capture
    # the tap: BGR at the tap size, the newest frame, stamped on the same clock
    assert len(o["taps"]) > 10 and o["tapped"] >= len(o["taps"]), (who, len(o["taps"]))
    for pts, t_mono, img in o["taps"]:
        assert isinstance(img, np.ndarray) and img.shape == (120, 160, 3) and img.dtype == np.uint8, (who, img.shape)
        assert pts >= 0 and now - 60 < t_mono < now, (who, pts, t_mono)
    stamps = [t for _, t, _ in o["taps"]]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps), who
    assert o["taps"][-1][2].std() > 1.0, "a picture, not a blank frame"
    # the run's video: the pre-roll from a keyframe at or before the asked time, then live
    w = o["writer"]
    assert o["again"] is None
    assert w.errors == 0 and w.frames > 0.7 * fps * 1.2 and 0 < w.preroll_frames < w.frames, (who, vars(w))
    assert w.first_frame is not None and 0 <= w.first_frame < o["frames_at_detach"], (who, w.first_frame)
    assert w.frames <= o["frames_at_detach"] - w.first_frame + 1, (who, w.frames, w.first_frame)
    assert o["t0_mono"] is not None and o["t0_mono"] <= o["t_attach"] - 0.6 + 0.05, (who, o["t0_mono"], o["t_attach"])
    # file frame 0 is the camera_frame record `first_frame`: its stamp is the file's t0
    assert abs(recs[w.first_frame][3] / 1e9 - o["t0_mono"]) < 1e-6, who
    path = os.path.join(o["run_dir"], "camera.mkv")
    assert w.size_bytes() == os.path.getsize(path) > 1000, (who, w.size_bytes())
    cap = cv2.VideoCapture(path)
    n_dec = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        assert img.shape == (240, 320, 3)
        n_dec += 1
    assert abs(n_dec - w.frames) <= 1, (who, n_dec, w.frames)
    return o["frames"], len(o["taps"]), w.frames, w.preroll_frames


def test_live_camera():
    tmp = tempfile.mkdtemp(prefix="camera_native_")
    try:
        py = live(slog.CameraCapture, tmp, "py")
        cc = live(native_cam.NativeCameraCapture, tmp, "cc")
        assert py["desc"] == cc["desc"], (py["desc"], cc["desc"])                 # the same pipeline, as text
        a, b = check_live(py, "python"), check_live(cc, "c++")
        # the two runs took the same seconds: the same counts, to a frame time or so
        assert abs(a[0] - b[0]) <= 12 and abs(a[2] - b[2]) <= 12, (a, b)
        return [f"python {a}", f"c++ {b}"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_restart():
    """The source ends after 40 frames; the camera is stopped and started again, twice, with a run's video open where this machine
    can write one. The frame numbers have no gap and no repeat, and every time rises: the records', the tap's, the file's. The
    "encoder" is none (raw frames, all keyframes), so that the camera's part runs without the encoder plugins."""
    import cv2
    tmp = tempfile.mkdtemp(prefix="camera_native_")
    try:
        rec = Recorder()
        cam = native_cam.NativeCameraCapture(dict(CFG, pipeline=(
            "videotestsrc num-buffers=40 is-live=true pattern=ball ! video/x-raw,format=I420,width={width},height={height},framerate={fps}/1 ! "
            "identity name=stamp silent=true ! appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false")),
            rec, 2.0, test_source=True, record_ring=rec)
        mkv = Gst.ElementFactory.find("matroskamux") is not None
        taps, t_start = [], []
        for k in range(3):
            t_start.append(time.monotonic())
            cam.start()
            if k == 0 and mkv:
                cam.attach_writer(tmp, time.monotonic())
            while cam.poll_bus():
                item = cam.take_tap(timeout=0.1)
                if item is not None:
                    taps.append(item)
            cam.core.stop()                             # the pipeline alone: the run's video stays open
            time.sleep(0.5)
        frames, pts = [v[0] for _, _, v, _ in rec.records], [v[1] for _, _, v, _ in rec.records]
        ts = [t for *_, t in rec.records]
        assert frames == list(range(120)), frames
        assert all(b > a for a, b in zip(pts, pts[1:])) and all(b > a for a, b in zip(ts, ts[1:])), (pts, ts)
        assert all(abs(t - (cam.base + p)) <= 1000 for t, p in zip(ts, pts)), "a record's time is base + pts_ns, across the restarts"
        for k in (1, 2):                                # the first frame of a start was captured after that start
            assert ts[40 * k] / 1e9 >= t_start[k] and ts[40 * k] - ts[40 * k - 1] > 0.45e9, (k, ts[40 * k], t_start[k])
        stamps = {t for _, t, _ in taps}
        assert len(taps) > 60 and [t for _, t, _ in taps] == sorted(stamps), taps
        assert all(min(abs(t - r / 1e9) for r in ts) < 1e-6 for t in stamps), "a tap picture's time is its frame's"
        kinds = [k for k, _ in rec.events]
        assert kinds == ["camera_started", "camera_eos", "camera_stopped"] * 3, rec.events
        assert "from frame 40 on" in rec.events[3][1] and "from frame 80 on" in rec.events[6][1], rec.events
        if not mkv:
            return f"{len(taps)} tap pictures; no matroskamux here: camera.mkv not tested"
        w = cam.detach_writer()
        assert w.errors == 0 and w.first_frame == 0 and w.frames == cam.encoded == 120, vars(w)
        cap, pos = cv2.VideoCapture(os.path.join(tmp, "camera.mkv")), []
        while cap.read()[0]:
            pos.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        assert len(pos) == 120 and all(abs(m - (p - pts[0]) / 1e6) < 2.0 for m, p in zip(pos, pts)), (len(pos), pos[-1], pts[-1] - pts[0])
        return len(taps), w.frames
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_camera_errors():
    rec = Recorder()
    a = raised(lambda: slog.CameraCapture(dict(CFG, pipeline="videotestsrc ! fakesink"), rec, 1.0, test_source=True))
    b = raised(lambda: native_cam.NativeCameraCapture(dict(CFG, pipeline="videotestsrc ! fakesink"), rec, 1.0,
                                                      test_source=True))
    assert a == b and a[0] == "RuntimeError", (a, b)
    assert raised(lambda: native_cam.NativeCameraCapture(
        dict(CFG, tap=False, pipeline="nosuchelement ! identity name=stamp silent=true ! appsink name=sink"),
        rec, 1.0)) is not None


TESTS = (test_with_tap, test_encoded_ring, test_mkv_source, test_recorded_run, test_live_camera, test_restart, test_camera_errors)


def main():
    global FLIGHTLOGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flightlogs", help="the recorded runs' root (default: local.yaml's `flightlogs:`)")
    FLIGHTLOGS = ap.parse_args().flightlogs
    if SKIP:
        print("SKIP", SKIP)
        return 0
    fails = 0
    for t in TESTS:
        try:
            r = t()
            print("PASS" if r is not None or t is not test_recorded_run else "SKIP", t.__name__,
                  "" if r is None else f"({r})")
        except AssertionError as e:
            import traceback
            fails += 1
            where = traceback.extract_tb(e.__traceback__)[-1]
            print("FAIL", t.__name__, f"line {where.lineno}: {where.line}:", str(e)[:2000])
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
