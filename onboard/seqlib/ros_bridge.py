"""The Python process on the ROS 2 graph: stage R2 of docs/architecture/cpp-port-and-ros2.md
(`--ros-bridge on`).

start_sequence.py keeps flying exactly as it does; every record it logs is ALSO published as a
ROS 2 message, on the topics the C++ nodes use, so Foxglove and rosbag2 see one process as they
will see the node graph:

    every record            /log/records   aigp_msgs/LogRecord (the log's declared schema)
    event                   /seq/events    aigp_msgs/Event
    fc_imu, fc_attitude,    /fc/imu, /fc/attitude, /fc/altitude, /fc/status, /fc/rc, /fc/battery
      fc_altitude, ...
    est                     /est/state     aigp_msgs/EstimatorState (what the record carries)
    cmd                     /seq/cmd       aigp_msgs/Cmd
    mapgate, assoc          /est/mapgate, /est/assoc
    camera_frame            /camera/frames

Nothing subscribes: the bridge cannot change what the process computes. It hangs on the flight
log's `publish` (every record goes through it), hands each record to a bounded queue and returns;
a thread of its own builds and publishes the messages. A full queue drops the record for ROS (the
log itself has it) and counts it; an exception in the thread ends the bridge, never the flight.

Needs the workspace sourced (rclpy and aigp_msgs): the session refuses to start otherwise, as it
does for a missing native module.
"""
import math
import queue
import threading

QUEUE = 8192


def _stamp(msg, t_ns):
    msg.header.stamp.sec = int(t_ns // 1_000_000_000)
    msg.header.stamp.nanosec = int(t_ns % 1_000_000_000)
    return msg


class RosBridge:
    def __init__(self, node_name="aigp_start_sequence"):
        try:
            import rclpy
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            import aigp_msgs.msg as m
        except ImportError as e:
            raise SystemExit(f"--ros-bridge on: {e}. Source the built workspace first "
                             "(source <base>/install/setup.bash; ros2_ws/build.sh says where)")
        self._rclpy, self._m = rclpy, m
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node(node_name)
        sensor = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        log = QoSProfile(depth=500, reliability=ReliabilityPolicy.RELIABLE)
        events = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        mk = self.node.create_publisher
        self._records = mk(m.LogRecord, "/log/records", log)
        # topic -> (publisher, builder)
        self._typed = {
            "event": (mk(m.Event, "/seq/events", events), self._event),
            "fc_imu": (mk(m.ImuSample, "/fc/imu", sensor), self._imu),
            "fc_attitude": (mk(m.FcAttitude, "/fc/attitude", sensor), self._fields(m.FcAttitude)),
            "fc_altitude": (mk(m.FcAltitude, "/fc/altitude", latest), self._fields(m.FcAltitude)),
            "fc_status": (mk(m.FcStatus, "/fc/status", latest), self._status),
            "fc_battery": (mk(m.FcBattery, "/fc/battery", latest), self._battery),
            "fc_rc": (mk(m.FcRc, "/fc/rc", latest), self._rc),
            "est": (mk(m.EstimatorState, "/est/state", latest), self._est),
            "cmd": (mk(m.Cmd, "/seq/cmd", log), self._fields(m.Cmd)),
            "mapgate": (mk(m.MapGateResult, "/est/mapgate", log), self._mapgate),
            "assoc": (mk(m.AssocStatus, "/est/assoc", latest), self._fields(m.AssocStatus)),
            "camera_frame": (mk(m.CameraFrame, "/camera/frames", log), self._fields(m.CameraFrame)),
        }
        self.dropped = 0
        self.published = 0
        self.error = None
        self._q = queue.Queue(QUEUE)
        self._thread = threading.Thread(target=self._run, name="ros-bridge", daemon=True)
        self._thread.start()

    # ---- the flight's side: never blocks, never raises -----------------------------------
    def attach(self, log):
        """Every record `log` takes is offered here too."""
        publish = log.publish
        import time

        def tapped(topic, fields, values, timestamp_ns=None):
            ts = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
            self.offer(topic, fields, values, ts)
            return publish(topic, fields, values, timestamp_ns=ts)
        log.publish = tapped
        return log

    def offer(self, topic, fields, values, t_ns):
        if self.error is not None:
            return
        try:
            self._q.put_nowait((topic, tuple(fields), tuple(values), t_ns))
        except queue.Full:
            self.dropped += 1

    def close(self):
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=1.0)
        try:
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:      # noqa: BLE001  the session is ending
            pass

    # ---- the bridge's thread ----------------------------------------------------------------
    def _run(self):
        try:
            while True:
                item = self._q.get()
                if item is None:
                    return
                topic, fields, values, t_ns = item
                self._records.publish(self._record(topic, fields, values, t_ns))
                typed = self._typed.get(topic)
                if typed is not None:
                    msg = typed[1](dict(zip(fields, values)), values)
                    if msg is not None:
                        typed[0].publish(_stamp(msg, t_ns))
                self.published += 1
        except Exception as e:      # noqa: BLE001  the bridge ends; the flight does not
            self.error = e
            print(f"[ros-bridge] stopped: {e!r}", flush=True)

    def _record(self, topic, fields, values, t_ns):
        m = self._m.LogRecord()
        _stamp(m, t_ns)
        m.topic = topic
        m.fields = [str(f) for f in fields]
        for v in values:
            if isinstance(v, bool):
                m.kinds.append(m.KIND_BOOL)
                m.ints.append(int(v))
            elif isinstance(v, int) or (hasattr(v, "__index__") and not isinstance(v, float)):
                m.kinds.append(m.KIND_INT)
                m.ints.append(int(v))
            elif isinstance(v, float) or hasattr(v, "__float__"):
                m.kinds.append(m.KIND_FLOAT)
                m.floats.append(float(v))
            else:
                m.kinds.append(m.KIND_TEXT)
                m.texts.append("" if v is None else str(v))
        return m

    # ---- the typed messages -----------------------------------------------------------------
    @staticmethod
    def _fields(cls):
        """A message whose fields are the record's, by name."""
        types = cls.get_fields_and_field_types()

        def build(d, _values):
            m = cls()
            for k, v in d.items():
                if k in types:
                    t = types[k]
                    setattr(m, k, str(v) if t == "string" else (float(v) if t in ("double", "float") else int(v)))
            return m
        return build

    def _event(self, d, _values):
        m = self._m.Event()
        m.kind, m.detail = str(d["kind"]), str(d["detail"])
        return m

    def _imu(self, d, _values):
        m = self._m.ImuSample()
        m.t_sent = float(d["t_sent"])
        m.acc_counts = [int(d["ax"]), int(d["ay"]), int(d["az"])]
        m.gyro_counts = [int(d["gx"]), int(d["gy"]), int(d["gz"])]
        return m

    def _status(self, d, _values):
        m = self._m.FcStatus()
        m.armed = bool(d["armed"])
        m.mode_flags = int(d["mode_flags"])
        m.arming_disable_flags = int(d["arming_disable_flags"])
        return m

    def _battery(self, d, _values):
        m = self._m.FcBattery()
        m.voltage_v, m.amps, m.mah = float(d["voltage_v"] or 0.0), float(d["amps"] or 0.0), int(d["mah"] or 0)
        return m

    def _rc(self, _d, values):
        m = self._m.FcRc()
        m.channels = [int(v) for v in values]
        return m

    def _est(self, d, _values):
        m = self._m.EstimatorState()
        m.header.frame_id = "map_ned"
        m.p = [float(d["px"]), float(d["py"]), float(d["pz"])]
        m.v = [float(d["vx"]), float(d["vy"]), float(d["vz"])]
        r, p, y = (math.radians(float(d[k])) for k in ("roll_deg", "pitch_deg", "yaw_deg"))
        m.rpy = [r, p, y]
        cr, sr, cp, sp, cy, sy = math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2), math.sin(y / 2)
        m.q = [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]
        m.acc_bias = [float(d["ab_x"]), float(d["ab_y"]), float(d["ab_z"])]
        m.gyro_bias = [math.radians(float(d[k])) for k in ("wb_x_dps", "wb_y_dps", "wb_z_dps")]
        m.sigma_p, m.sigma_v = float(d["sig_p"]), float(d["sig_v"])
        m.at_rest, m.armed = bool(d["at_rest"]), bool(d["armed"])
        return m

    def _mapgate(self, d, _values):
        m = self._m.MapGateResult()
        for k in ("t_cap", "range_m", "az_deg", "el_deg", "reproj_px", "nis", "nis_f", "deweight", "sig_h", "det_ms", "offer_ms"):
            setattr(m, k, float(d[k]))
        m.status, m.gate, m.method = str(d["status"]), str(d["gate"]), str(d["method"])
        m.accepted, m.bearing, m.reloc = bool(d["accepted"]), bool(d["bearing"]), bool(d["reloc"])
        m.n_hyp = int(d["n_hyp"])
        m.n = [float(d["nx"]), float(d["ny"]), float(d["nz"])]
        return m
