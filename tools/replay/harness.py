"""start_sequence.py on the virtual clock: the threads made tasks, the board's inputs from a log.

Two ways to fly the unchanged sequence deterministically (tools/replay/run.py drives both):

* **replay** -- a recorded run's inputs, in their logged time order: `fc_imu`, `fc_attitude`,
  `fc_altitude`, `fc_status`, `fc_rc`, `fc_battery` from its flight.aigplog, re-encoded as the MSP
  replies they were decoded from and handed to the real `Poller._handle`; the camera's frames
  from camera.mkv at their `camera_frame` capture times, through the real detector worker
  (vision_proc, its own process, as on the board). The sequence's commands go nowhere: the
  recorded flight is the plant.
* **fake** -- the fake FC, pilot and gate sources of seqlib/fakes.py, as `--fake` flies them,
  with the Poller's own schedule run as a task (each request 1 ms, the real link's round trip).

What the harness replaces, and why each one is behaviour-neutral for the numbers it produces:

| Thread on the board | Here |
|---|---|
| `fc-poll` (Poller._loop) | `ReplayPoller` / `VirtualPoller`: tasks; decode and publish are Poller's own |
| `msp-rc-tx` (RCTransmitter._loop) | `VirtualTransmitter`: one task per frame, the loop body copied |
| `stall-guard` | a task every 50 ms, the loop body copied |
| `gate-feeder` + the worker | `ReplayGateSource`: the worker process is real; the feeder's "newest frame when free" is scheduled on the clock with a fixed detector latency |
| GStreamer camera | `ReplayCamera`: frame stamps only (no recording) |
| KeyPoller | no keys |

Numbers that measure the machine and not the flight are fixed: every wall-clock duration the
sequence measures (`offer_ms`, `estimator_predict_max_ms`) reads 0 on the virtual clock, and
the detector's `det_ms` is the latency the case names. The detector's wall-clock budgets must
be off (params DET_V2_BUDGET_MS, DET_V2_OBSERVE_BUDGET_MS, VIS_OBSERVE_BUDGET_MS = 0), or its
output depends on the machine's speed; run.py sets them.
"""
import math
import struct
import threading

import numpy as np

from vclock import VirtualClock  # noqa: F401  (re-exported for run.py)


# ---------------------------------------------------------------- the log's inputs ---
INPUT_TOPICS = ("fc_imu", "fc_attitude", "fc_altitude", "fc_status", "fc_rc", "fc_battery")
_STREAM_OF = {"fc_imu": "imu", "fc_attitude": "attitude", "fc_altitude": "altitude",
              "fc_status": "status", "fc_rc": "rc", "fc_battery": "battery"}


def read_inputs(aigplog):
    """(inputs, frames): the FC records in time order as (t, stream, values, t_sent), and the
    camera_frame records as (t_mono_s, frame number)."""
    from topic_log import iter_records
    rows, frames = [], []
    for r in iter_records(aigplog, on_truncated="stop"):
        if r.get("type") != "data":
            continue
        t = r["timestamp_ns"] / 1e9
        if r["topic"] in _STREAM_OF:
            v = dict(zip(r["fields"], r["values"]))
            rows.append((t, r["sequence"], _STREAM_OF[r["topic"]], v))
        elif r["topic"] == "camera_frame":
            v = dict(zip(r["fields"], r["values"]))
            frames.append((t, int(v["frame"])))
    rows.sort(key=lambda x: (x[0], x[2], x[1]))
    frames.sort()
    return [(t, s, v) for t, _, s, v in rows], frames


def encode_reply(stream, v, fc):
    """The MSP reply a logged record was decoded from (seqlib.link.Poller._handle's formats).
    Every logged value is an exact integer ratio (deg/10, cm/100, ...), so decoding this gives
    back the logged value bit for bit. `fc` holds what the log does not carry (sensor flags,
    PID profile)."""
    if stream == "imu":
        return struct.pack("<9h", int(v["ax"]), int(v["ay"]), int(v["az"]),
                           int(v["gx"]), int(v["gy"]), int(v["gz"]), 0, 0, 0)
    if stream == "attitude":
        return struct.pack("<3h", int(round(v["roll_deg"] * 10)), int(round(v["pitch_deg"] * 10)),
                           int(round(v["yaw_deg"])))
    if stream == "altitude":
        return struct.pack("<ih", int(round(v["alt_m"] * 100)), int(round(v["vario_mps"] * 100)))
    if stream == "status":
        # the layout FakeLink answers and _parse_status reads: the flags at byte 17
        return (struct.pack("<HHHIB", 0, 0, int(fc["sensor_flags"]), int(v["mode_flags"]), int(fc["pid_profile"]))
                + struct.pack("<HH", 0, 0) + bytes([0, 26]) + struct.pack("<I", int(v["arming_disable_flags"]))
                + bytes([0]))
    if stream == "rc":
        ch = [int(v[f"fn{i}"]) for i in range(len(v))]
        return struct.pack(f"<{len(ch)}H", *ch)
    if stream == "battery":
        volts = float(v["voltage_v"])
        return struct.pack("<BHHhH", min(255, int(volts * 10)), int(v["mah"]), 0,
                           int(round(v["amps"] * 100)), int(round(volts * 100)))
    raise ValueError(stream)


# ------------------------------------------------------------------- the pieces ------
# The flight code this harness COPIES rather than calls (a loop that sleeps cannot run as a
# task): the sha256 of each one's source when the copy below was last checked against it. An
# edit to any of them stops the harness until its copy is re-read and the hash updated -- the
# baseline must never be made by a stale copy of the code it stands for.
COPIED = {
    "seqlib.link.Poller._loop": "e77cc3f67d8da5d3",                     # VirtualPoller._step/_reply
    "msp_rc.RCTransmitter._loop": "8d11fcd9ab7b198e",                   # VirtualTransmitter._frame
    "msp_rc.RCTransmitter.close": "a7cedd44cd936470",                   # VirtualTransmitter.close
    "start_sequence.StartSequence.stall_guard": "9f093de3899e77af",     # start_stall_guard's tick
    "start_sequence.StartSequence._start_stall_guard": "89643bd5cfa61d61",   # its Python branch
    "msp_rc.RCTransmitter.set_control_sane": "5a624c946756e861",             # VirtualNativeTransmitter.set_control_sane's record
}


def check_copies(ss):
    import hashlib
    import inspect
    from seqlib.link import Poller
    from msp_rc import RCTransmitter
    have = {"seqlib.link.Poller._loop": Poller._loop, "msp_rc.RCTransmitter._loop": RCTransmitter._loop,
            "msp_rc.RCTransmitter.close": RCTransmitter.close,
            "start_sequence.StartSequence.stall_guard": ss.StartSequence.stall_guard,
            "start_sequence.StartSequence._start_stall_guard": ss.StartSequence._start_stall_guard,
            "msp_rc.RCTransmitter.set_control_sane": RCTransmitter.set_control_sane}
    stale = [k for k, f in have.items()
             if hashlib.sha256(inspect.getsource(f).encode()).hexdigest()[:16] != COPIED[k]]
    if stale:
        raise SystemExit("tools/replay/harness.py copies flight code that has changed since the copy was "
                         f"checked: {', '.join(stale)}. Re-read each against its copy here, bring the copy "
                         "up to date, then update COPIED with the new hash.")


def make_classes(clock, ss, case):
    """The replacements, bound to this clock, the start_sequence module and the case."""
    from seqlib.link import Poller
    from seqlib.consts import AIRBORNE, MSP_RAW_IMU, MSPError, MSPTimeout
    from msp_rc import RCTransmitter, AUX_HIGH, AUX_LOW
    from seqlib.sources import CameraGateSource
    check_copies(ss)
    steps = case.setdefault("_steps", [])

    def step(topic, fields, values):
        """One step of a module's inputs or outputs, for the per-step comparison (not the log)."""
        steps.append((topic, fields, values, int(round(clock.t * 1e9))))

    class ReplayLink:
        """What the sequence asks the FC outside the poller: the probe at start, the mode
        ids, the rate profile, the transmitter's sends (absorbed)."""

        def __init__(self, *_a, **_k):
            self.sent = 0

        def open(self):
            return self

        def close(self):
            pass

        is_open = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def send(self, cmd, payload=b""):
            self.sent += 1

        def set_raw_rc(self, channels):
            self.sent += 1

        def arm_bit(self):
            return 0

        def request(self, cmd, payload=b"", timeout=None, retries=2):
            import msp as mspmod
            if cmd == mspmod.MSP_BOXIDS:
                return bytes(case["fc"]["box_ids"])
            if cmd == mspmod.MSP_RC_TUNING:
                return bytes(case["fc"]["rc_tuning"])
            if cmd in (mspmod.MSP_STATUS, getattr(mspmod, "MSP_STATUS_EX", -1)):
                first = next(v for _, s, v in case["_inputs"] if s == "status")
                return encode_reply("status", first, case["fc"])
            raise MSPTimeout(f"replay: no reply for MSP {cmd}")

        def status(self):
            from seqlib.link import _parse_status
            import msp as mspmod
            return _parse_status(self.request(mspmod.MSP_STATUS), arm_bit=0)

    def pollers(Base):
        """ReplayPoller and VirtualPoller over `Base`: seqlib.link.Poller, or NativePoller (--native-fc on)."""

        class ReplayPoller(Base):
            """The log's FC records, each delivered at its own time through Poller._handle."""

            def start(self):
                self._arm_bit = 0
                self._running = True
                self._i = 0
                rows = case["_inputs"]
                # the session opens after the log's first records: catch up silently to now,
                # exactly as the board's poller had been running before the sequence looked
                if rows:
                    clock.at(rows[0][0], self._next)
                return self

            def _next(self):
                rows = case["_inputs"]
                if not self._running or self._i >= len(rows):
                    return
                t, stream, v = rows[self._i]
                self._i += 1
                self.ticks += 1
                t_sent = v.get("t_sent", t) if stream == "imu" else t
                payload = encode_reply(stream, v, case["fc"])
                step("step_fc_reply", ("stream", "t_sent", "payload"), (stream, t_sent, payload.hex()))
                try:
                    self._handle(stream, payload, t, t_sent)
                except Exception as e:                  # noqa: BLE001  as Poller._loop does
                    self.log.event("warn", f"poller decode {stream}: {e!r}")
                if self._i < len(rows):
                    clock.at(rows[self._i][0], self._next)

            def stop(self):
                self._running = False

        class VirtualPoller(Base):
            """Poller._loop as tasks: the same _pick, one request per millisecond."""

            def start(self):
                try:
                    self._arm_bit = self.link.arm_bit()
                except Exception:                       # noqa: BLE001
                    self._arm_bit = 0
                self._running = True
                clock.at(clock.t, self._step)
                return self

            def _step(self):
                if not self._running:
                    return
                now = clock.t
                name, next_due = self._pick(now)
                if name is None:
                    clock.at(max(next_due, now), self._step)
                    return
                step("step_fc_pick", ("stream",), (name,))
                cmd = MSP_RAW_IMU if name == "imu" else self.STREAMS[name][0]
                try:
                    p = self.link.request(cmd, timeout=self.reply_timeout, retries=0)
                except MSPTimeout:
                    self.timeouts += 1
                    clock.at(now + 0.001, self._step)
                    return
                except MSPError as e:                   # Poller._loop (2026-11-18): counted, polling goes on
                    self.msp_errors += 1
                    self.link_error = e
                    clock.at(now + 0.001, self._step)
                    return
                except OSError as e:                    # the port is reopened with a backoff (50 ms here), polling goes on
                    self.io_errors += 1
                    self.link_error = e
                    clock.at(now + 0.05, self._step)
                    return
                self.link_error = None
                clock.at(now + 0.001, lambda: self._reply(name, p, now))

            def _reply(self, name, p, t_sent):
                step("step_fc_reply", ("stream", "t_sent", "payload"), (name, t_sent, bytes(p).hex()))
                self.ticks += 1
                try:
                    self._handle(name, p, clock.t, t_sent)
                except Exception as e:                  # noqa: BLE001
                    self.log.event("warn", f"poller decode {name}: {e!r}")
                self._step()

            def stop(self):
                self._running = False

        return ReplayPoller, VirtualPoller

    ReplayPoller, VirtualPoller = pollers(Poller)

    class VirtualTransmitter(RCTransmitter):
        """RCTransmitter with its loop body run as one task per frame (msp_rc._loop)."""

        def start(self):
            if self._running:
                return self
            self._running = True
            self._next_tick = clock.t
            self._frame()
            return self

        def set_control(self, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=None):
            step("step_rc_set", ("roll", "pitch", "yaw", "throttle", "aux"),
                 (float(roll), float(pitch), float(yaw), float(throttle), repr(aux) if aux else ""))
            return super().set_control(roll, pitch, yaw, throttle, aux)

        def _frame(self):
            if not self._running:
                return
            now = clock.t
            with self._lock:
                stale = self._last_command_at and now - self._last_command_at > self.command_timeout_s
                if stale and self.engaged:                  # in the air: the last frame again (2026-11-18)
                    self.timeouts += 1
                    self.air_holds += 1
                elif stale:
                    self._rc = self._idle_frame()
                    self._armed_request = False
                    self.timeouts += 1
                rc = list(self._rc)
                rc[self.arm_channel] = AUX_HIGH if self._armed_request else AUX_LOW
            step("step_rc_frame", ("stale",) + tuple(f"ch{i}" for i in range(len(rc))), (int(bool(stale)),) + tuple(rc))
            self.link.set_raw_rc(rc)
            self.frames_sent += 1
            self._started_evt.set()
            self._next_tick += self.period
            clock.at(max(self._next_tick, now), self._frame)

        def close(self, disarm_hold_s=0.3):
            if not self._running:
                return
            self.disarm()
            t_end = clock.t + disarm_hold_s
            while clock.t < t_end:
                clock.sleep(self.period)
            self._running = False

    def native_classes():
        """--native-fc on: the C++ FC link's pollers and transmitter on the clock. Imported only
        when a case asks for them (the module must be built: native/build.sh fc_link)."""
        from seqlib.link import NativePoller
        from fc_link_native import NativeRCTransmitter, GUARD_PERIOD_S

        class VirtualNativeTransmitter(NativeRCTransmitter):
            """NativeRCTransmitter's stream as one task per frame, and its stall guard's check
            as one task per 50 ms: VirtualTransmitter's and start_stall_guard's schedule, the
            frame and the rule the C++ core's."""

            def start(self):
                if self._running:
                    return self
                self._running = True
                self._next_tick = clock.t
                self._frame()
                return self

            _rec_last = (0.0, 0.0, 0.0, 0.0)     # the sticks as last given: TxCore::last_stick_ (msp_rc's _last_stick)

            def set_control(self, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=None):
                step("step_rc_set", ("roll", "pitch", "yaw", "throttle", "aux"),
                     (float(roll), float(pitch), float(yaw), float(throttle), repr(aux) if aux else ""))
                r = super().set_control(roll, pitch, yaw, throttle, aux)
                self._rec_last = (roll, pitch, yaw, throttle)
                return r

            def set_control_sane(self, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, aux=None):
                # What the sequence calls since 2026-11-18 (start_sequence, native_seq). The C++ core sanitizes inside
                # set_control_sane and never comes back through set_control, so without this nothing was recorded and
                # every case's step_rc_set differed under --native-fc. Recorded as the Python twin records it:
                # msp_rc.RCTransmitter.set_control_sane replaces each non-finite stick by the last one given and calls
                # set_control, whose record is the sticks that reach the FC (COPIED pins that rule).
                v = [x if math.isfinite(x) else self._rec_last[i] for i, x in enumerate((roll, pitch, yaw, throttle))]
                good = {k: x for k, x in aux.items() if math.isfinite(x)} if aux else aux
                step("step_rc_set", ("roll", "pitch", "yaw", "throttle", "aux"),
                     (float(v[0]), float(v[1]), float(v[2]), float(v[3]), repr(good) if good else ""))
                n = super().set_control_sane(roll, pitch, yaw, throttle, aux)
                self._rec_last = tuple(v)
                return n

            def _frame(self):
                if not self._running:
                    return
                now = clock.t
                stale, rc = self.core.frame(now)
                step("step_rc_frame", ("stale",) + tuple(f"ch{i}" for i in range(len(rc))), (int(bool(stale)),) + tuple(rc))
                self.link.set_raw_rc(rc)
                self.core.note_sent()
                self._started_evt.set()
                self._next_tick += self.period
                clock.at(max(self._next_tick, now), self._frame)

            def wait_until_streaming(self, timeout=2.0):
                return self

            def close(self, disarm_hold_s=0.3):
                if not self._running:
                    return
                self.disarm()
                t_end = clock.t + disarm_hold_s
                while clock.t < t_end:
                    clock.sleep(self.period)
                self._running = False

            def guard_start(self, stall_s, throttle, on_stall=None):
                self._on_stall = on_stall
                gen = self.core.guard_start(float(stall_s), float(throttle))

                def tick():
                    r = self.core.guard_tick(gen, clock.t)
                    if r < 0:
                        return
                    if r > 0:
                        # the setpoint the guard applied, as the Python's set_control recorded it. Since 2026-11-18 that is
                        # the last commanded throttle (guard_throttle only when none was ever sent), which the tick's
                        # set_control has just made last_throttle; guard_throttle recorded the old descent's 0.35
                        step("step_rc_set", ("roll", "pitch", "yaw", "throttle", "aux"),
                             (0.0, 0.0, 0.0, float(self.core.last_throttle), ""))
                        self._stalled()
                    clock.at(clock.t + GUARD_PERIOD_S, tick)
                clock.at(clock.t + GUARD_PERIOD_S, tick)
                return gen

        rp, vp = pollers(NativePoller)
        return dict(ReplayNativePoller=rp, VirtualNativePoller=vp, VirtualNativeTransmitter=VirtualNativeTransmitter)

    class NoKeys:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def poll(self):
            keys = case.setdefault("_keys", [])      # a `key` fault's pending keystroke
            return keys.pop(0) if keys else None

    def start_stall_guard(seq):
        """StartSequence.stall_guard's loop body, every 50 ms, while its generation lasts."""
        seq._control_gen += 1
        gen = seq._control_gen

        def tick():
            if gen != seq._control_gen or seq.phase in ("DONE", "WAIT_CLOSE", "HANDBACK"):
                return
            a = seq.a
            if seq.phase in AIRBORNE and clock.t - seq._tick_t > a.stall_s:
                try:
                    seq.tx.set_control(0.0, 0.0, 0.0, getattr(seq.tx, "last_throttle", 0.0)
                                       or max(a.idle_throttle, a.hover_throttle - 0.05))
                except Exception:                   # noqa: BLE001
                    pass
                seq.warn_once("stall", "control loop stalled: streaming level at the last throttle")
            clock.at(clock.t + 0.05, tick)
        # the thread's `while` is tested before its first sleep: started in a closed phase it ends
        if seq.phase in ("DONE", "WAIT_CLOSE", "HANDBACK"):
            return
        clock.at(clock.t + 0.05, tick)

    class ReplayCamera:
        """The camera as the sequence sees it: frames counted by their capture stamps."""

        def __init__(self, frames):
            self.stamps = [t for t, _ in frames]

        @property
        def frames(self):
            import bisect
            return bisect.bisect_right(self.stamps, clock.t)

        def poll_bus(self):
            pass

        def attach_writer(self, run_dir, t_from):
            pass

        def detach_writer(self):
            return None

        def stop(self):
            pass

    class ReplayGateSource(CameraGateSource):
        """CameraGateSource with the feeder on the clock: when the worker is free it takes the
        newest frame not yet taken (or waits for the next one), the real worker measures it
        at once, and the result is handed to the sequence `latency_s` later. The worker is
        vision_proc's, in its own process, fed the recorded frame scaled to the tap."""

        def __init__(self, camera, range_m, attitude_fn, log, min_area_px=3000.0, map_mode=False,
                     range_max_m=None, cam_dt_s=0.0, range_min_m=None, param_rows=None):
            import gate_hold
            import vision_proc
            self.camera, self.attitude_fn, self.log = camera, attitude_fn, log
            self.cam_dt_s = float(cam_dt_s)
            self.meas = gate_hold.GateMeasurement(range_m, min_area_px=min_area_px, range_min_m=range_min_m,
                                                  range_max_m=range_max_m)
            self.map_mode = bool(map_mode)
            self.lock = threading.Lock()          # CameraGateSource.poll takes it
            self.queue = []
            self.n_frames = self.n_sightings = self.n_errors = 0
            self.t_last_frame = None
            self.ms_last = float("nan")
            self.running = True
            self.latency_s = float(case["detector"]["latency_ms"]) * 1e-3
            self.video = case["_video"]
            tap = dict((r[0], r[1]) for r in (param_rows or [])).get("DET_CALIB_FRAME_W")
            self.video.tap_width(0 if tap is None else int(tap))   # what the board's tap is scaled to
            self.last_idx = -1                    # index into the camera's frame list
            self.proc, self.conn = vision_proc.start(dict(
                range_m=float(range_m), min_area_px=float(min_area_px), map_mode=self.map_mode,
                range_min_m=self.meas.range_min_m, range_max_m=self.meas.range_max_m,
                params=list(param_rows or [])))
            # run.py --sightings: the detector's output comes from a file (camera frame -> the
            # sightings it published), in the worker's place; the worker still starts (its start-up
            # events and the time it takes are the replay's) but is never given a frame
            self.inject = case.get("_sightings")
            self.pipelined = False                # DET_V2_PIPELINE on in the worker (its start-up event)
            self.n_fed, self.prev_fed = 0, None
            while True:                           # its start-up events, then ("ready",)
                msg = self.conn.recv()
                if msg[0] == "event":
                    if "frame pipelining on" in str(msg[-1]):
                        self.pipelined = True
                    self._take(msg)
                    continue
                if msg[0] != "ready":
                    raise RuntimeError(f"gate worker: {msg!r}")
                break
            # the worker's own start (spawn, imports, the detector's first build) before it
            # takes a frame: 0185 created its gate source at 104.485 s and the worker said it
            # was up at 104.968 s -- and which frames the pad's camera-pitch measurement gets
            # depends on it (docs/testing/replay.md)
            clock.at(clock.t + float(case["detector"].get("startup_ms", 0.0)) * 1e-3, self._free)

        def _free(self):
            """The worker is free at clock.t: feed it, or wait for the next frame."""
            import bisect
            if not self.running:
                return
            stamps = case["_frames"]
            k = bisect.bisect_right(stamps, (clock.t, 1 << 62)) - 1
            if k <= self.last_idx:
                if self.last_idx + 1 < len(stamps):
                    clock.at(stamps[self.last_idx + 1][0], self._free)
                return
            self.last_idx = k
            t_frame, frame_no = stamps[k]
            img = self.video.frame(frame_no)
            if img is None:                        # not in the file: the next one
                clock.at(clock.t, self._free)
                return
            t_cap = t_frame + self.cam_dt_s
            roll, pitch, _yaw = self.attitude_fn(t_cap)
            if self.inject is not None:
                self._inject(t_cap, frame_no, roll, pitch)
                return
            mf = self.motion_fn                    # DET_RS_CORRECT: as CameraGateSource._loop
            motion = None if mf is None else mf(t_cap)
            self.sync_tilt()                       # the pad's camera-pitch correction, as CameraGateSource._loop
            if motion is None:
                self.conn.send(("frame", t_cap, roll, pitch, img.shape))
            else:
                self.conn.send(("frame", t_cap, roll, pitch, img.shape, motion))
            self.conn.send_bytes(np.ascontiguousarray(img).reshape(-1))
            fed = case.get("_frames_fed")
            if fed is not None:                    # run.py --frames-fed: what the detector was given, in order
                fed.append((t_cap, frame_no))
            t_done = clock.t + self.latency_s
            while True:                            # events now; the result when it is due
                msg = self.conn.recv()
                if msg[0] == "event":
                    self._take(msg)
                    continue
                break
            if msg[0] == "result" and msg[1] is not None and self.map_mode:
                t_c, ss_, _ms, rp = msg[1]
                msg = ("result", (t_c, ss_, self.latency_s * 1e3, rp), self.latency_s * 1e3)
            elif msg[0] == "result":
                msg = ("result", msg[1], self.latency_s * 1e3)

            def deliver(msg=msg):
                self._take(msg)
                self._free()
            clock.at(t_done, deliver)

        def _inject(self, t_cap, frame_no, roll, pitch):
            """_free with the detector's output read from run.py --sightings instead of measured:
            the same schedule (this frame taken now, its result due `latency_s` later) and, with the
            worker's pipelining on, the same one-frame lag (round k answers frame k-1; round 0
            answers None) -- what vision_proc.worker does. `frame` is the fed count, as the worker's
            n_frames; `det` the row's out_rank.

            A row with its own `lat_s` (run.py read_sightings; the out-of-sequence acceptance test) is
            handed over on its own, at the capture + lat_s, one group per distinct lat_s of the picture
            (as the ROS graph's main-net and GSC rows reach the estimator as separate messages); the
            rest, and the worker's being free again, at `latency_s` as before -- which frames are taken
            does not depend on lat_s."""
            import map_fusion
            fed = case.get("_frames_fed")
            if fed is not None:
                fed.append((t_cap, frame_no))
            cur = (self.n_fed, t_cap, frame_no, roll, pitch)
            self.n_fed += 1
            if self.pipelined:
                due, self.prev_fed = self.prev_fed, cur
            else:
                due = cur
            item = None
            own = {}                               # lat_s -> its rows' sightings
            if due is not None and self.map_mode:
                j, t_c, cf, r_, p_ = due
                ss_ = []
                for row in self.inject.get(int(cf), []):
                    s_ = map_fusion.Sighting(t_c, row["pos"], row["normal"], range_trusted=row["range_trusted"],
                                             range_sigma_m=row["range_sigma_m"], reproj_px=row["reproj_px"],
                                             area_px=row["area_px"], method=row["method"],
                                             opening_center=row["opening_center"], frame=j, det=row["det"],
                                             pos_cov_body=row.get("pos_cov"), normal_sigma=row.get("cov_normal_sigma"),
                                             partial=(None if row.get("partial") is None else
                                                      map_fusion.Partial(**row["partial"])))
                    (own.setdefault(row["lat_s"], []) if "lat_s" in row else ss_).append(s_)
                item = (t_c, ss_, self.latency_s * 1e3, (r_, p_))
                for lat, ss2 in sorted(own.items()):
                    m2 = ("result", (t_c, ss2, lat * 1e3, (r_, p_)), lat * 1e3)
                    clock.at(max(clock.t, t_c + lat), lambda m2=m2: self._take(m2))
            msg = ("result", item, self.latency_s * 1e3)

            def deliver(msg=msg):
                self._take(msg)
                self._free()
            clock.at(clock.t + self.latency_s, deliver)

        def stop(self):
            self.running = False
            try:
                self.conn.send(("stop",))
            except (OSError, BrokenPipeError):
                pass
            self.proc.join(timeout=5.0)
            if self.proc.is_alive():
                self.proc.terminate()

    def install_faults(seq, faults):
        """cases.yaml `faults:` -- what the fakes cannot do on their own, injected on the clock
        when the sequence reaches `phase` and has been in it `after_s`:

          link_loss    the FC link raises OSError from then on, or for `seconds` and then reconnects
                       (the poller counts it and retries; no longer fatal, 2026-11-18)
          set_control_error  the transmitter's set_control raises OSError for `seconds` (the
                       sequence counts and warns, never kills)
          link_silent  every request times out for `seconds` (MSPTimeout: the link is alive,
                       the FC is not answering -- the telemetry-stall watchdog's case); `cmds`: only these MSP commands
          stall        the control loop blocks for `seconds` while every task runs on (the
                       stall guard's case)
          key          the operator's key `key` at the console (k: the kill key)

        Each fires once and logs a `fault` event, so the baseline shows where it came in."""
        pending = [dict(f) for f in faults or ()]
        silent = {"until": None, "cmds": None}
        dead = {"until": None}        # the link raises OSError while clock.t < until (inf: for good)
        sc_fail = {"until": None}

        def wrap_link():
            link = seq.link
            _req = link.request

            def request(cmd, *a, **kw):
                if dead["until"] is not None and clock.t < dead["until"]:
                    raise OSError("fault: link lost")
                if silent["until"] is not None and clock.t < silent["until"] and (silent["cmds"] is None or cmd in silent["cmds"]):
                    raise MSPTimeout("fault: no reply")
                return _req(cmd, *a, **kw)
            link.request = request

        def fire(f):
            seq.log.event("fault", f"{f['kind']} in {seq.phase} after {f['after_s']:g} s"
                          + (f" for {f['seconds']:g} s" if "seconds" in f else "")
                          + (f", key {f['key']!r}" if "key" in f else ""))
            if f["kind"] == "link_loss":
                dead["until"] = clock.t + float(f["seconds"]) if "seconds" in f else float("inf")
            elif f["kind"] == "set_control_error":
                sc_fail["until"] = clock.t + float(f["seconds"])
                tx = seq.tx

                def failing(orig):
                    def call(*a, **kw):
                        if sc_fail["until"] is not None and clock.t < sc_fail["until"]:
                            raise OSError("fault: set_control failed")
                        return orig(*a, **kw)
                    return call
                tx.set_control = failing(tx.set_control)
                if hasattr(tx, "set_control_sane"):
                    tx.set_control_sane = failing(tx.set_control_sane)
            elif f["kind"] == "link_silent":
                silent.update(until=clock.t + float(f["seconds"]), cmds=f.get("cmds"))
            elif f["kind"] == "stall":
                case["_stall_s"] = float(f["seconds"])
            elif f["kind"] == "key":
                case.setdefault("_keys", []).append(str(f["key"]))
            else:
                raise ValueError(f"unknown fault {f['kind']!r}")

        def watch():
            if seq.link is not None and not getattr(seq.link, "_fault_wrapped", False):
                wrap_link()
                seq.link._fault_wrapped = True
            for f in list(pending):
                if seq.phase == f["phase"] and clock.t - seq.t_phase >= float(f.get("after_s", 0.0)):
                    pending.remove(f)
                    fire(f)
            if pending:
                clock.at(clock.t + 0.01, watch)
        if pending:
            clock.at(clock.t, watch)

    return dict(native_classes=native_classes, install_faults=install_faults, ReplayLink=ReplayLink, ReplayPoller=ReplayPoller, VirtualPoller=VirtualPoller,
                VirtualTransmitter=VirtualTransmitter, NoKeys=NoKeys, start_stall_guard=start_stall_guard,
                ReplayCamera=ReplayCamera, ReplayGateSource=ReplayGateSource)


# ------------------------------------------------------------------- the video -------
class Video:
    """camera.mkv decoded in order, by CAMERA frame number: file frame k is camera frame
    k + first_frame (meta.json video.first_frame, which run.py requires; never assumed 0:
    docs/testing/replay.md). Scaled to the tap width with bilinear interpolation, as
    tools/detector_equiv.py does (the board's tap is GStreamer's scaler; the regression
    needs the same pixels every run, not the board's)."""

    def __init__(self, path, first_frame):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.first = int(first_frame)
        self.pos = 0                       # the file frame the next read returns
        self.tap_w = self.tap_h = 0        # 0: the file's own size
        self.n_decoded = 0

    def tap_width(self, w):
        self.tap_w = int(w)
        self.tap_h = int(round(self.tap_w * 9 / 16))

    def frame(self, camera_frame):
        k = int(camera_frame) - self.first
        if k < self.pos:
            raise RuntimeError(f"video: frame {camera_frame} asked after file frame {self.pos}")
        while self.pos < k:
            if not self.cap.grab():
                return None
            self.pos += 1
        ok, img = self.cap.read()
        if not ok:
            return None
        self.pos += 1
        self.n_decoded += 1
        if self.tap_w > 0 and img.shape[1] != self.tap_w:
            img = self.cv2.resize(img, (self.tap_w, self.tap_h), interpolation=self.cv2.INTER_LINEAR)
        return np.ascontiguousarray(img)
