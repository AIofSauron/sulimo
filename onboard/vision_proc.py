"""The gate detector in a process of its own (start_sequence.CameraGateSource).

Why a process and not the thread it was: Python runs one thread at a time (the GIL), and
the detector's per-frame Python and small-numpy work (~100 ms a frame at the 960 tap)
stalled the MSP poller and the ESKF in the same interpreter -- Gollum 0087-0099 logged the
IMU at 46 Hz with 100-160 ms gaps and `estimator_predict_max_ms` 15-37 ms against ~0.5 ms
uncontended (2026-09-19). With the IMU at 200 Hz feeding a predict every sample, that no
longer fits. The camera stays in the parent (Argus admits one process, and the parent
records camera.mkv and the pre-roll); the parent hands the worker the newest tapped frame
each time the worker is free, and gets back exactly what the thread produced.

Protocol on one duplex Pipe:
  parent -> worker: ("frame", t_cap, roll, pitch, shape) then the frame's bytes; ("stop",)
  worker -> parent: ("ready",) once started; ("result", item, det_ms) or ("error", text)
                    after each frame, which also means ready again; ("event", level, text)

`item` is what CameraGateSource used to queue: a gate_hold.Sighting, or in map mode
(t_cap, [map_fusion.Sighting ...], det_ms, (roll, pitch)). Both pickle (plain __slots__
data). The worker is started with the spawn context (the parent runs GStreamer threads,
which fork does not survive); `cfg['params']` carries the parent's parameter layers
(params.export(), plus DET_CALIB_FRAME_W for the tap) and the worker applies them first.
"""
import math
import os
import sys
import time

import params
from seqlib.core_cfg import v3_arms


def _screens(gd):
    """What the DETECTOR MODULE itself says is screening its output, printed beside the
    camera model so the console states it instead of implying it.

    start_sequence prints the same three from the parameters it set; this line
    prints them from the loaded module, in the worker, which is the process that runs
    them. On 2026-09-19 the two would have disagreed -- the environment then named a mode and
    the flown gate_detector.py had no publish gate in it at all (board_vs_checkout.md
    3.4) -- and nothing on the console could have shown that. Now it can."""
    mode = gd.detector_mode() if hasattr(gd, "detector_mode") else "classical"
    if mode == "classical":
        return "gate detector: mode classical -- no v2 in the loop"
    thresholds = ""
    if params.get("DET_V2_NATIVE", live=True):
        # The C++ thresholds against the Python ones, VALUE by value -- what let a 3.0 px
        # .so run under a 2.0 px Python config on 2026-09-19 (H0). Never fatal here: the
        # hard refusal is in gate_v2_native._fields, which has already run by now.
        try:
            import gate_v2_native
            thresholds = ", C++ thresholds %s" % gate_v2_native.defaults_checked()
        except Exception as e:                    # noqa: BLE001
            thresholds = ", C++ thresholds UNCHECKED (%s)" % e
    arms = v3_arms(gd)
    return ("gate detector: mode %s, DET_VERIFIED_ONLY %s, localize filter %s%s%s"
            % (mode,
               "ON (the publish gate)" if getattr(gd, "DET_VERIFIED_ONLY", False)
               else "OFF -- every v2 candidate is published",
               gd.localize_filter_state() if hasattr(gd, "localize_filter_state")
               else "ABSENT from this gate_detector.py",
               thresholds, "; " + arms if arms else ""))


def _announce(meas):
    """The camera model the detector loaded (was CameraGateSource._announce)."""
    gd, _ = meas._detector()
    cal = os.path.basename(os.path.dirname(str(gd.CALIB_SOURCE))) if gd.CALIB_SOURCE else "SIM PINHOLE"
    return (f"gate detector: calibration {cal}, fx {gd.FX:.0f} px at {gd.IMG_W}x{gd.IMG_H}, "
            f"mount tilt {math.degrees(gd.CAMERA_TILT):+.1f} deg, camera "
            f"({gd.CAM_OFFSET_BODY[0]:.3f}, {gd.CAM_OFFSET_BODY[1]:.3f}, {gd.CAM_OFFSET_BODY[2]:.3f}) m "
            f"from the CG (body fwd/right/down; added to every fix), "
            f"gate outer {gd.GATE_OUTER_SIZE_M:.5f} m / opening {gd.GATE_INNER_SIZE_M:.5f} m "
            f"(detector in its own process, pid {os.getpid()})")


def _pipeline(conn):
    """DET_V2_PIPELINE=1: the module that drives the C++ frame pipeline, else None.

    It only means anything on the native v2 path (the two stage threads ARE
    PipelineV2::segment and corners_of + judge_all), so with either switch off it is
    ignored and said so rather than silently doing nothing."""
    if not params.get("DET_V2_PIPELINE", live=True):
        return None
    if params.get("GATE_DETECTOR_MODE", live=True) == "learned":
        # the net's frame is synchronous; a pipelined v2 segmentation of every frame would only
        # feed the fallback's few frames, one frame late, and cost the CPU on all the others
        conn.send(("event", "info", "gate detector: DET_V2_PIPELINE ignored in learned mode -- the net "
                                    "runs on each frame as it comes, the classical fallback on the same frame"))
        return None
    on = lambda v: bool(params.get(v, live=True))
    if not (on("DET_CORNERS_V2") and on("DET_V2_NATIVE")):
        conn.send(("event", "warn", "gate detector: DET_V2_PIPELINE=1 ignored -- it needs "
                                    "DET_CORNERS_V2=1 and DET_V2_NATIVE=1 (the C++ v2 path)"))
        return None
    try:
        import gate_v2_native
    except Exception as e:                        # noqa: BLE001  not a reason to lose the flight
        conn.send(("event", "warn", f"gate detector: DET_V2_PIPELINE=1 ignored ({e})"))
        return None
    conn.send(("event", "info",
               "gate detector: frame pipelining on (the segmentation of frame k+1 runs while "
               "the corners and verdict of frame k do; each result carries its OWN frame's "
               "t_cap and arrives one frame later)"))
    return gate_v2_native


class NetdetSightings(list):
    """A map-mode item's sightings with the learned detector's netdet record for the frame
    (`.netdet`, gate_net.NETDET_FIELDS) riding along: start_sequence._poll_map logs it as the
    `netdet` topic. A list, so every reader of the item is unchanged; it pickles."""

    def __init__(self, items, netdet):
        super().__init__(items)
        self.netdet = netdet


class CornerSightings(list):
    """A map-mode item's sightings with each one's corner pixels riding along (`.corners`, one
    (uv8, vis8, corners_px) per sighting, in the detector's working pixels, distorted): --walk only
    (cfg["walk"]), which logs them so the map can re-solve every fix through the camera file. A
    list, so every reader of the item is unchanged; it pickles."""

    def __init__(self, items, corners):
        super().__init__(items)
        self.corners = corners


def worker(conn, cfg):
    """The child's main: measure each frame the parent sends, send the result back.

    With DET_V2_PIPELINE=1 the round is submit(frame k) then poll(frame k-1) then measure
    and send frame k-1: the parent's flow control is unchanged (one message per frame, which
    is what frees the worker for the next), the first frame answers ("result", None) because
    nothing is finished yet, and the "stop" drains the frame still in flight."""
    try:
        os.nice(int(cfg.get("nice", 5)))          # below the flight process, whatever its Nice
    except OSError:
        pass
    for p in cfg.get("sys_path", []):
        if p not in sys.path:
            sys.path.insert(0, p)
    # The parent's parameter layers, FIRST: this is a fresh interpreter (spawn) and every
    # flight module reads its parameters at import. Nothing below this line imports one
    # before it runs. (Until 2026-09-21 the worker inherited them through os.environ.)
    import params
    params.apply_export(cfg.get("params", []))
    import numpy as np
    import gate_hold
    meas = gate_hold.GateMeasurement(cfg["range_m"], min_area_px=cfg["min_area_px"],
                                     range_min_m=cfg["range_min_m"], range_max_m=cfg["range_max_m"])
    map_mode = bool(cfg["map_mode"])
    # (gate_detector, GateDetector), built lazily; "tilt": the pad's camera-pitch correction (rad) the parent
    # last sent ("tilt" message), the vertical's mount tilt = the file's + this (gate_detector.upright_for)
    state = {"n_frames": 0, "det": None, "tilt": 0.0}

    def detector():
        if state["det"] is None:
            state["det"] = meas._detector()   # the same pair GateMeasurement.measure uses
        return state["det"]

    def pose_unc():
        """The measured-covariance annotator (POSE_COV_NOISE_FILE; None = off), built once from the detector's own constants."""
        if "unc" not in state:
            path = params.get("POSE_COV_NOISE_FILE", live=True)
            state["unc"] = None
            if path:
                import pose_uncertainty as pu
                detector()
                state["unc"] = pu.from_noise_file(path)
        return state["unc"]

    def item_for(img, t_cap, roll, pitch, motion=None, tilt=0.0):
        """One frame -> what CameraGateSource queues. On a pipelined frame the detector
        recomputes nothing: gate_v2_native's poll installed this frame's corners and
        verdicts, and they are keyed on THIS image object (gate_detector._v2_detect)."""
        t0 = time.monotonic()
        if map_mode:
            import map_fusion
            gd, map_det = detector()
            # the four --gate-detector modes live in gate_detector.observe_all (v2 first, the
            # classical cascade on the same frame where v2 accepted nothing, or the other way
            # round; GATE_DETECTOR_MODE in this worker's environment), the v2 output through
            # the same publish gate as the classical's -- see there
            # --gate-upright: the frame's vertical from the attitude it came with (gate_upright.py),
            # an ARGUMENT to every normal test of the frame; None under `body` (the flown calls)
            up = gd.upright_for(roll, pitch, tilt)
            if up is None:
                dets = [d for d in map_det.detect(img) if d.label == gd.GATE_LABEL]
                obs = map_det.observe_all(dets, img_bgr=img)
            else:
                dets = [d for d in map_det.detect(img, upright=up) if d.label == gd.GATE_LABEL]
                obs = map_det.observe_all(dets, img_bgr=img, upright=up)
            if motion is not None:
                # DET_RS_CORRECT: the frame's own motion hint (the parent's MotionHintSource),
                # the list moved to its capture time (gate_detector.GateDetector.rs_correct). Every
                # mode's list, the learned mode's (the net's sightings or its V1pV2/V3 fallback's) too
                obs = map_det.rs_correct(obs, motion, img.shape)
            unc = pose_unc()
            ss = [map_fusion.Sighting.from_observation(o, t_cap, frame=state["n_frames"], det=i, unc=unc)
                  for i, o in enumerate(obs)]
            nd = getattr(map_det, "last_netdet", None)
            if nd is not None:
                ss = NetdetSightings(ss, dict(nd))
            if cfg.get("walk"):                   # --walk: the pixels each fix was solved from
                ss = CornerSightings(ss, [tuple(None if v is None else np.asarray(v, dtype=float) for v in
                                                (getattr(o, "uv8", None), getattr(o, "vis8", None), getattr(o, "corners_px", None)))
                                          for o in obs])
            item = (t_cap, ss, (time.monotonic() - t0) * 1e3, (roll, pitch))
        else:
            item = meas.measure(img, roll, pitch, t_cap)
        state["n_frames"] += 1
        return item

    pipe = _pipeline(conn)
    # Two frame buffers while pipelining: the frame in flight must survive the arrival of the
    # next one (one buffer, reused, would be rewritten under it). ONE otherwise, as before.
    bufs = [None, None]
    prev = None                                   # the submitted frame's (img, t_cap, roll, pitch, motion)
    n_recv, announced = 0, False

    def drain(sent):
        """The frame `sent` = (img, t_cap, roll, pitch, motion) was submitted to, out of the
        pipeline: its own image copy (the one the cached corners belong to) and its own
        capture time, which is the epoch the ESKF rewinds to."""
        res = pipe.pipeline_poll(wait=True)
        if res is None:                           # nothing in flight: measure our own copy
            return item_for(sent[0], sent[1], sent[2], sent[3], sent[4], sent[5])
        t_cap_p, img_p, _gcs, _verdicts = res
        return item_for(img_p, t_cap_p, sent[2], sent[3], sent[4], sent[5])

    conn.send(("ready",))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return                                # the parent is gone
        if msg[0] == "tilt":                      # the pad's camera-pitch correction, from the next frame on
            state["tilt"] = float(msg[1])
            continue
        if msg[0] == "stop":
            if pipe is not None:
                try:
                    if prev is not None:
                        conn.send(("result", drain(prev), 0.0))
                except Exception:                 # noqa: BLE001  the parent may already be gone
                    pass
                pipe.pipeline_stop()
            return
        _, t_cap, roll, pitch, shape = msg[:5]
        motion = msg[5] if len(msg) > 5 else None     # DET_RS_CORRECT's hint, when the parent sent one
        n = int(np.prod(shape))
        slot = (n_recv % 2) if pipe is not None else 0
        if bufs[slot] is None or len(bufs[slot]) != n:
            bufs[slot] = bytearray(n)             # writable, reused frame to frame
        conn.recv_bytes_into(bufs[slot])
        img = np.frombuffer(bufs[slot], np.uint8).reshape(shape)
        n_recv += 1
        t0 = time.monotonic()
        try:
            if not announced:
                conn.send(("event", "info", _announce(meas)))
                gd = detector()[0]
                conn.send(("event", "info", _screens(gd)))
                if (map_mode and gd.detector_mode() != "classical"
                        and not getattr(gd, "DET_VERIFIED_ONLY", False)):
                    # start_sequence refuses this at parse time unless --allow-unverified,
                    # so reaching it means the module and the environment disagree -- a
                    # mixed tree, which is exactly what flew on 2026-09-19 (H0).
                    conn.send(("event", "FAIL", "gate detector: DET_VERIFIED_ONLY is OFF in the "
                                                "detector worker with a v2 mode -- the publish "
                                                "gate is NOT in the loop"))
                announced = True
            if pipe is None:
                conn.send(("result", item_for(img, t_cap, roll, pitch, motion, state["tilt"]),
                           (time.monotonic() - t0) * 1e3))
                continue
            # gate_detector's OWN K/dist, which is what _v2_detect passes (they carry
            # FRAME_SCALE and every DET_* override): the pipeline has to segment the frame
            # in the same camera, or its corners are not the ones the cache is asked for.
            gd = detector()[0]
            up = gd.upright_for(roll, pitch, state["tilt"]) if map_mode else None
            if up is None:
                pipe.pipeline_submit(img, t_cap, K=gd.CAMERA_MATRIX, dist=gd.DIST_COEFFS)
            else:
                pipe.pipeline_submit(img, t_cap, K=gd.CAMERA_MATRIX, dist=gd.DIST_COEFFS, upright=up)
            sent, prev = prev, (img, t_cap, roll, pitch, motion, state["tilt"])
            item = None if sent is None else drain(sent)    # frame k-1, if there was one
            # A None item means "no sighting this round" to the parent (start_sequence
            # CameraGateSource._take) and still frees the worker for the next frame.
            conn.send(("result", item, (time.monotonic() - t0) * 1e3))
        except Exception as e:                    # noqa: BLE001  the detector must not take the flight down
            conn.send(("error", f"{type(e).__name__}: {e}"))


def start(cfg):
    """Start the worker; returns (process, parent's end of the pipe)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    parent_end, child_end = ctx.Pipe(duplex=True)
    cfg = dict(cfg, sys_path=list(sys.path))
    proc = ctx.Process(target=worker, args=(child_end, cfg), name="gate-detector", daemon=True)
    proc.start()
    child_end.close()
    return proc, parent_end
