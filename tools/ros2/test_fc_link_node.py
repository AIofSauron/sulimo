#!/usr/bin/env python3
"""fc_link_node against a fake FC on a pseudo-terminal: the ROS graph's only hardware-facing node,
exercised without hardware (stage R1 of docs/architecture/cpp-port-and-ros2.md).

    source ~/aigp_ros2/install/setup.bash
    python3 -s tools/ros2/test_fc_link_node.py

The fake FC is onboard/msp/test_msp_loopback.py's: it answers MSP v1 on a PTY and keeps the last
MSP_SET_RAW_RC frame. The node is started on that PTY with a bundle made for it, and held to:

    the streams     /fc/imu, /fc/attitude, /fc/altitude, /fc/status, /fc/rc, /fc/battery arrive, at
                    about their poll rates, with the fake's values decoded
    /fc/link        open, no error, the mode names from MSP_BOXIDS, the rate profile, the frame
                    being streamed
    /cmd/sticks     reaches the FC as an RC frame: the sticks in microseconds, the throttle
                    clamped by --max-throttle, ARM never high
    the stale rule  a command older than --cmd-timeout-s is neutralised (sticks centred, throttle low)
    the stall guard airborne, with the control loop's tick older than --stall-s: the level,
                    frame at the last commanded throttle (2026-11-18; not a descent), not the stale rule's zero
    the start       nothing is sent to an FC that boots armed until the pilot disarms; late replies are asked for again
    RATE            (--fc-mode acro) the stall guard levels on the FC's attitude at the hover throttle, or holds zero rates when that is stale
    a dry run       the sticks stream, the throttle never above idle
    PREFLIGHT       with the other nodes: rates_type other than BETAFLIGHT and a map other than AETR1234 are FAILs; an estimator that
                    stalls is a failed check, and the session goes on when it is back
    BEGIN_FLIGHT    in RATE with a hover law, before guidance has the FC's rate curves (an FC that answers MSP_RC_TUNING late):
                    guidance waits and builds its law from the FC's curves when they come, never refuses it
    read_only:=true the look's FC link (look.launch.py, 2026-11-23): the streams still arrive, and the fake FC receives NOT ONE
                    MSP_SET_RAW_RC frame and no other write, even with /cmd/sticks and an airborne /seq/status published at it

Linux only (PTY, the workspace sourced).
"""
import os
import pty
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

MSP_BOXIDS, MSP_STATUS, MSP_RAW_IMU, MSP_RC, MSP_ATTITUDE, MSP_ALTITUDE, MSP_ANALOG = 119, 101, 102, 105, 108, 109, 110
MSP_RC_TUNING, MSP_RX_MAP, MSP_SET_RAW_RC = 111, 64, 200
RC_TUNING = bytes([55, 0, 75, 75, 70, 0, 54, 68, 114, 6, 0, 57, 55, 0, 0, 100, 206, 7, 206, 7, 206, 7, 0])


class FakeFc:
    def __init__(self):
        self.master, slave = pty.openpty()
        self.name = os.ttyname(slave)
        self.rc = [1500] * 8
        self.frames = 0
        self.cmds = []                     # every MSP command received, in order
        self.armed = False
        self.silent = set()                # the commands it does not answer
        self.attitude = (-12.3, 4.5)       # roll right +, pitch nose down + (Betaflight)
        self.tuning, self.rx_map = RC_TUNING, bytes([0, 1, 3, 2, 4, 5, 6, 7])       # AETR1234
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _reply(cmd, payload=b""):
        body = bytes((len(payload), cmd)) + payload
        crc = 0
        for b in body:
            crc ^= b
        return b"$M>" + body + bytes((crc,))

    def _run(self):
        buf = bytearray()
        while True:
            try:
                buf.extend(os.read(self.master, 4096))
            except OSError:
                return
            while True:
                i = buf.find(b"$M<")
                if i < 0:
                    del buf[:max(0, len(buf) - 2)]
                    break
                del buf[:i]
                if len(buf) < 6 or len(buf) < 6 + buf[3]:
                    break
                size, cmd = buf[3], buf[4]
                payload = bytes(buf[5:5 + size])
                del buf[:6 + size]
                self.cmds.append(cmd)
                if cmd in self.silent:
                    continue
                if cmd == MSP_BOXIDS:
                    r = bytes([0, 1, 2, 13, 50])
                elif cmd == MSP_ATTITUDE:
                    r = struct.pack("<3h", *(round(10 * x) for x in self.attitude), 271)
                elif cmd == MSP_RAW_IMU:
                    r = struct.pack("<9h", 1, 2, 512, 5, 6, 7, 0, 0, 0)
                elif cmd == MSP_ALTITUDE:
                    r = struct.pack("<ih", 137, 0)
                elif cmd == MSP_ANALOG:
                    r = struct.pack("<BHHhH", 165, 350, 99, 512, 1652)
                elif cmd == MSP_RC:
                    r = struct.pack("<8H", *self.rc)
                elif cmd == MSP_RC_TUNING:
                    r = self.tuning
                elif cmd == MSP_RX_MAP:
                    r = self.rx_map
                elif cmd == MSP_STATUS:
                    r = (struct.pack("<HHHIB", 312, 0, 0b100011, 0b10 | self.armed, 2) + struct.pack("<H", 21) + struct.pack("<H", 125)
                         + bytes([0]) + bytes([26]) + struct.pack("<I", 0) + bytes([0]))
                elif cmd == MSP_SET_RAW_RC:
                    n = len(payload) // 2
                    self.rc = list(struct.unpack(f"<{n}H", payload[:n * 2]))[:8]
                    self.frames += 1
                    r = b""
                else:
                    r = b""
                os.write(self.master, self._reply(cmd, r))


def main():
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        import aigp_msgs.msg as m
    except ImportError as e:
        print(f"SKIP: {e} (source the built workspace)")
        return 0
    fc = FakeFc()
    tmp = tempfile.mkdtemp(prefix="aigp_fc_link_")
    bundle = os.path.join(tmp, "bundle.json")
    subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", bundle, "--", "--drone", "gollum", "--config", "", "--law", "level",
                    "--fake", "--gate-source", "fake", "--camera", "off", "--port", fc.name, "--max-throttle", "0.6", "--cmd-timeout-s", "0.5",
                    "--stall-s", "0.3", "--hover-throttle", "0.4", "--idle-throttle", "0.05", "--runs-dir", tmp],
                   check=True, cwd=REPO, stdout=subprocess.DEVNULL)        # --fake: the options' resolution only; the node is real
    # the executable itself (`ros2 run` would leave it running behind its wrapper), its console to a file
    from ament_index_python.packages import get_package_prefix, get_package_share_directory
    os.chdir(os.path.join(get_package_share_directory("aigp_nodes"), "config", "fastdds_local"))     # where the launch starts every process of a localhost-only run
    exe = os.path.join(get_package_prefix("aigp_nodes"), "lib", "aigp_nodes", "fc_link_node")
    console = os.path.join(tmp, "fc_link_node.txt")
    node_proc = subprocess.Popen([exe, "--aigp-bundle", bundle, "--ros-args", "-p", f"bundle:={bundle}"], stdout=open(console, "w"), stderr=subprocess.STDOUT)
    rclpy.init()
    n = rclpy.create_node("fc_link_test")
    got, last = {}, {}
    be = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
    rel = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    for T, topic, q in [(m.ImuSample, "/fc/imu", be), (m.FcAttitude, "/fc/attitude", be), (m.FcAltitude, "/fc/altitude", be),
                        (m.FcStatus, "/fc/status", be), (m.FcRc, "/fc/rc", be), (m.FcBattery, "/fc/battery", be), (m.FcLink, "/fc/link", be)]:
        def cb(x, topic=topic):
            got[topic] = got.get(topic, 0) + 1
            last[topic] = x
        n.create_subscription(T, topic, cb, q)
    sticks = n.create_publisher(m.StickCommand, "/cmd/sticks", rel)
    WRITES = (MSP_SET_RAW_RC, 99, 205, 206, 207, 208, 209, 210, 216, 217, 250)    # RC, SET_ARMING_DISABLED, every MSP_SET_* this stack knows, EEPROM
    status = n.create_publisher(m.SequencerStatus, "/seq/status", QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))

    def spin(seconds, each=None):
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            if each:
                each()
            rclpy.spin_once(n, timeout_sec=0.02)

    def stamp(msg, t):
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), int((t - int(t)) * 1e9)
        return msg

    fails = []
    helpers = []                # every other node started here: a check that raised left them running, in every later node test

    def check(label, cond, extra=""):
        print(f"{'PASS' if cond else 'FAIL'} {label} {extra}")
        if not cond:
            fails.append(label)

    try:
        spin(3.0)
        got.clear()
        spin(2.0)
        hz = {k: v / 2.0 for k, v in got.items()}
        check("streams arrive", all(k in hz for k in ("/fc/imu", "/fc/attitude", "/fc/altitude", "/fc/status", "/fc/rc", "/fc/battery", "/fc/link")),
              str({k: round(v, 1) for k, v in sorted(hz.items())}))
        check("imu near its poll rate", 120 <= hz.get("/fc/imu", 0) <= 260, f"{hz.get('/fc/imu', 0):.0f} Hz")
        a = last.get("/fc/attitude")
        check("attitude decoded", a is not None and (a.roll_deg, a.pitch_deg, a.yaw_deg) == (-12.3, 4.5, 271.0))
        i = last.get("/fc/imu")
        check("imu decoded", i is not None and list(i.acc_counts) == [1, 2, 512] and list(i.gyro_counts) == [5, 6, 7])
        alt = last.get("/fc/altitude")
        check("altitude decoded", alt is not None and alt.alt_m == 1.37)
        b = last.get("/fc/battery")
        check("battery decoded", b is not None and abs(b.voltage_v - 16.52) < 1e-9, f"{b.voltage_v if b else None}")
        s = last.get("/fc/status")
        check("status decoded", s is not None and not s.armed and list(s.modes_active) == ["ANGLE"] and s.pid_profile == 2
              and s.sensor_flags == 0b100011, f"{list(s.modes_active) if s else None}")
        link = last.get("/fc/link")
        check("link state", link is not None and link.open and link.error == "" and list(link.boxes) == ["ARM", "ANGLE", "HORIZON", "BEEPER", "MSP OVERRIDE"]
              and bytes(link.rc_tuning) == RC_TUNING and bytes(link.rx_map) == fc.rx_map and link.imu_hz > 100, f"{list(link.boxes) if link else None}")
        check("idle frame streamed", fc.frames > 100 and fc.rc[:5] == [1500, 1500, 1000, 1500, 1000], str(fc.rc))

        def cmd(thr):
            c = stamp(m.StickCommand(), time.monotonic())
            c.roll, c.pitch, c.yaw, c.throttle = 0.2, -0.4, 0.1, thr
            sticks.publish(c)
        spin(0.6, lambda: cmd(0.3))
        check("sticks reach the FC", fc.rc[:5] == [1600, 1300, 1300, 1550, 1000], str(fc.rc))
        spin(0.6, lambda: cmd(0.9))
        check("throttle clamped by --max-throttle 0.6", fc.rc[2] == 1600 and fc.rc[4] == 1000, str(fc.rc))
        spin(1.2)
        check("stale command neutralised", fc.rc[:4] == [1500, 1500, 1000, 1500], str(fc.rc))

        # the stall guard: the loop ticks while airborne, then stops
        def tick(phase="HOVER", u_hover=0.37):             # not the guard's own throttle, 0.4 - 0.05
            st = stamp(m.SequencerStatus(), time.monotonic())
            st.phase, st.airborne, st.u_hover = phase, True, u_hover
            status.publish(st)
            cmd(0.4)
        spin(1.0, tick)
        check("flying: the command streams", fc.rc[2] == 1400, str(fc.rc))
        spin(1.0)           # no tick, no command: past --stall-s 0.3
        want = 1400      # the last commanded throttle (0.4), level sticks: not a descent (2026-11-18)
        check("stall guard: level, at the last throttle", fc.rc[:4] == [1500, 1500, want, 1500], f"{fc.rc} (want throttle {want})")
        check("ARM never sent high", fc.rc[4] == 1000)
        check("the flight form wrote only RC frames (no other MSP_SET_*)", not any(c in fc.cmds for c in WRITES if c != MSP_SET_RAW_RC),
              str(sorted(set(fc.cmds))))

        # ---- read_only:=true (the look): a second node on a second fake FC, the same topics published at it
        node_proc.terminate()
        node_proc.wait(timeout=5)
        fc2 = FakeFc()
        b2 = os.path.join(tmp, "bundle_ro.json")
        subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", b2, "--", "--drone", "gollum", "--config", "", "--law", "level",
                        "--fake", "--gate-source", "fake", "--camera", "off", "--port", fc2.name, "--max-throttle", "0.6",
                        "--runs-dir", tmp], check=True, cwd=REPO, stdout=subprocess.DEVNULL)
        node_proc = subprocess.Popen([exe, "--aigp-bundle", b2, "--ros-args", "-p", f"bundle:={b2}", "-p", "read_only:=true"], stdout=open(console, "w"),
                                     stderr=subprocess.STDOUT)
        last.clear()
        got.clear()
        spin(3.0)
        got.clear()
        spin(2.0, tick)                            # airborne ticks and 0.4 throttle commands, published at a read-only link
        check("read_only: the streams arrive", all(k in got for k in ("/fc/imu", "/fc/attitude", "/fc/status", "/fc/link")), str(sorted(got)))
        lk = last.get("/fc/link")
        check("read_only: /fc/link open, nothing sent", lk is not None and lk.open and lk.frames_sent == 0, f"{lk.frames_sent if lk else None}")
        check("read_only: NO RC frame and no write reached the FC", fc2.frames == 0 and not any(c in fc2.cmds for c in WRITES),
              f"rc frames {fc2.frames}, commands seen {sorted(set(fc2.cmds))}")

        # ---- RATE, and an FC that boots armed and answers late: nothing goes out until the pilot disarms
        def restart(fc, *extra):
            nonlocal node_proc
            node_proc.terminate()
            node_proc.wait(timeout=5)
            b = os.path.join(tmp, f"bundle_{os.path.basename(fc.name)}.json")
            subprocess.run([sys.executable, "-s", os.path.join(HERE, "bundle.py"), "--out", b, "--", "--drone", "gollum", "--config", "", "--law", "level",
                            "--fake", "--gate-source", "fake", "--camera", "off", "--port", fc.name, "--max-throttle", "0.6", "--fc-mode", "acro",
                            "--hover-throttle", "0.4", "--idle-throttle", "0.05", "--runs-dir", tmp, *extra],
                           check=True, cwd=REPO, stdout=subprocess.DEVNULL)
            node_proc = subprocess.Popen([exe, "--aigp-bundle", b, "--ros-args", "-p", f"bundle:={b}"], stdout=open(console, "w"),
                                         stderr=subprocess.STDOUT)
            last.clear()
            return b
        fc3 = FakeFc()
        fc3.armed, fc3.silent = True, {MSP_BOXIDS, MSP_RC_TUNING, MSP_RX_MAP}
        b3 = restart(fc3)
        spin(3.0)
        lk = last.get("/fc/link")
        check("no reply to the three questions: the link says so, no RC frame", lk is not None and not lk.open and not lk.boxes
              and not lk.rc_tuning and not lk.rx_map and fc3.frames == 0, f"rc frames {fc3.frames}")
        fc3.silent.clear()
        spin(2.0)
        lk = last["/fc/link"]
        check("answered late: the link has them", len(lk.boxes) == 5 and bytes(lk.rc_tuning) == RC_TUNING and bytes(lk.rx_map) == fc3.rx_map)
        check("the FC booted armed: still no RC frame, the link not open", fc3.frames == 0 and not lk.open and last["/fc/status"].armed,
              f"rc frames {fc3.frames}")
        fc3.armed = False
        spin(1.5)
        check("disarmed: the idle frame streams, the link open", fc3.frames > 20 and fc3.rc[:5] == [1500, 1500, 1000, 1500, 1000]
              and last["/fc/link"].open, f"rc frames {fc3.frames} {fc3.rc}")

        # ---- the stall guard in RATE (--rate-stall-s 0.2): level on the FC's own attitude at the hover throttle
        for s in (1.0, -1.0):
            fc3.attitude = (20.0 * s, 10.0 * s)            # right and nose down, then left and nose up
            spin(0.5, tick)
            check("RATE: the command streams", fc3.rc[:3] == [1600, 1300, 1400], str(fc3.rc))
            spin(0.5)
            check(f"RATE guard, roll {20 * s:+.0f} pitch {10 * s:+.0f}: turned back, at the hover throttle",
                  (fc3.rc[0] - 1500) * s < -20 and (fc3.rc[1] - 1500) * s < -20 and fc3.rc[2:5] == [1370, 1500, 1000], str(fc3.rc))
        fc3.silent = {MSP_ATTITUDE}
        spin(0.6)
        check("RATE guard, the attitude stale: zero rates at the hover throttle", fc3.rc[:5] == [1500, 1500, 1370, 1500, 1000], str(fc3.rc))
        for what, kw, want in (("no hover throttle given: the guard's own", dict(u_hover=0.0), 1350),
                               ("landing: the throttle the landing had reached", dict(phase="LAND"), 1400)):
            spin(0.5, lambda: tick(**kw))
            spin(0.5)
            check(f"RATE guard, {what}", fc3.rc[2] == want, f"{fc3.rc} (want {want})")

        # ---- guidance in RATE on an estimate 0.5 s old (--rate-stall-s 0.2): the same throttles, through the link to the FC
        guidance = subprocess.Popen([os.path.join(os.path.dirname(exe), "guidance_node"), "--aigp-bundle", b3, "--ros-args", "-p", f"bundle:={b3}"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        helpers.append(guidance)
        est = n.create_publisher(m.EstimatorState, "/est/state", rel)

        def old_estimate(phase, controlled):
            t = time.monotonic()
            est.publish(stamp(m.EstimatorState(), t - 0.5))
            st = stamp(m.SequencerStatus(), t)
            st.phase, st.airborne, st.streaming, st.controlled, st.u_hover, st.thr = phase, True, True, controlled, 0.37, 0.31
            if controlled:
                st.thr = 0.0                               # the sequencer's own, for the ticks no law flies
            status.publish(st)
        spin(1.5)
        for what, phase, controlled, want in (("no law flies: the sequencer's throttle", "LAND", False, 1310),
                                              ("landing: the throttle the landing had reached", "LAND", True, 1310),
                                              ("on the course: the hover throttle", "COURSE", True, 1370)):
            spin(0.6, lambda: old_estimate(phase, controlled))
            check(f"guidance, the estimate old, {what}", fc3.rc[2] == want, f"{fc3.rc} (want {want})")
        guidance.terminate()
        guidance.wait(timeout=5)

        # ---- a dry run: the sticks go out (the props-off direction check), the throttle never above idle, the guard's included
        fc4 = FakeFc()
        restart(fc4, "--dry-run")
        spin(2.0)
        spin(0.5, tick)
        check("dry run: the sticks stream, the throttle at idle", fc4.rc[:3] == [1600, 1300, 1050], str(fc4.rc))
        spin(0.5)
        check("dry run: the guard's throttle at idle", fc4.rc[0] != 1600 and fc4.rc[2] == 1050, str(fc4.rc))

        # ---- PREFLIGHT reads them: a rates_type or a map the sticks are not made for is a FAIL
        for good in (False, True):
            fc5 = FakeFc()
            if not good:
                fc5.tuning, fc5.rx_map = RC_TUNING[:22] + bytes([3]), bytes([0, 1, 2, 3, 4, 5, 6, 7])       # ACTUAL rates; AERT
            b5 = restart(fc5)
            said = []
            sub = n.create_subscription(m.Event, "/seq/events", lambda e: said.append(e.detail), QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE))
            others = [subprocess.Popen([os.path.join(os.path.dirname(exe), x), "--aigp-bundle", b5, "--ros-args", "-p", f"bundle:={b5}"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT) for x in ("estimator_node", "guidance_node", "sequencer_node", "logger_node")]
            helpers += others

            def heard(prefix, seconds):
                t_end = time.monotonic() + seconds
                while time.monotonic() < t_end and not any(x.startswith(prefix) for x in said):
                    spin(0.2)
                return [x for x in said if x.startswith(prefix)]
            heard(("not ready", "READY"), 25.0)
            spin(0.5)
            got2 = [x for x in said if "rate curves" in x.split(":")[0] or "receiver map" in x.split(":")[0]]
            want2 = ("PASS rate curves", "PASS receiver map: AETR1234") if good else ("FAIL rate curves: rates_type 3", "FAIL receiver map: not AETR1234")
            check(f"PREFLIGHT, the FC's rates and map {'right' if good else 'wrong'}", all(any(x.startswith(w) for x in got2) for w in want2), str(got2 or said[-5:]))
            if good:
                rest = heard(("PASS IMU at rest", "FAIL IMU at rest"), 0.0)
                said.clear()
                others[0].send_signal(signal.SIGSTOP)
                failed = heard("FAIL IMU at rest: TimeoutError", 20.0)
                check("PREFLIGHT, the estimator stalled: a failed check, the session goes on", failed and others[2].poll() is None,
                      str(failed or said[-5:]))
                said.clear()
                others[0].send_signal(signal.SIGCONT)
                check("PREFLIGHT, the estimator back: its check as before", rest and heard(rest[0][:16], 25.0), str(said[-5:]))
            for o in others:
                o.terminate()
                o.wait(timeout=10)
            n.destroy_subscription(sub)

        # ---- RATE with a hover law, BEGIN_FLIGHT before guidance's /fc/link has the FC's rate curves (Gimli, 2026-12-08): guidance
        # waits for them and builds the law when they come. It used to refuse, and that refusal, in WAIT_ARM, used up the sequencer's
        # landing on every later guidance error of the flight
        fc6 = FakeFc()
        fc6.silent = {MSP_RC_TUNING}
        b6 = restart(fc6, "--law", "hover")
        said = []
        sub = n.create_subscription(m.Event, "/seq/events", lambda e: said.append(e.detail), QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE))
        others = [subprocess.Popen([os.path.join(os.path.dirname(exe), x), "--aigp-bundle", b6, "--ros-args", "-p", f"bundle:={b6}"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT) for x in ("estimator_node", "guidance_node", "sequencer_node", "logger_node")]
        helpers += others
        refused = lambda: [x for x in said if "no RATE flight on default rate curves" in x]      # noqa: E731
        started = lambda: [x for x in said if x.startswith("sequencer node: law hover")]         # noqa: E731
        waiting = lambda: [x for x in said if x.startswith("hover law: waiting for the FC's rate curves")]     # noqa: E731
        built = lambda: [x for x in said if x.startswith("hover law: rate curves from FC")]       # noqa: E731
        t_end = time.monotonic() + 20.0             # the session starts in a few seconds, and BEGIN_FLIGHT with it
        while time.monotonic() < t_end and not refused() and not (started() and waiting()):
            spin(0.2)
        spin(1.5)                                   # the FC still silent: nothing is built meanwhile
        check("RATE, BEGIN_FLIGHT before the FC answers MSP_RC_TUNING: guidance waits, no refusal",
              started() and waiting() and not refused() and not built(), str((started() + waiting() + refused() + built()) or said[-5:]))
        fc6.silent.clear()
        passed = lambda: [x for x in said if x.startswith("PASS rate curves")]                   # noqa: E731
        t_end = time.monotonic() + 20.0
        while time.monotonic() < t_end and not refused() and not (built() and passed()):
            spin(0.2)
        for o in others:
            o.terminate()
            o.wait(timeout=10)
        n.destroy_subscription(sub)
        check("RATE, the curves answered late: guidance builds its law from the FC's, never refuses it",
              built() and passed() and not refused(), str(built() + refused() or said[-8:]))
    finally:
        for p in helpers:
            if p.poll() is None:
                p.kill()            # SIGKILL: the estimator may be stopped (the stall above), and a stopped process does not see SIGTERM
                p.wait()
        node_proc.terminate()
        try:
            node_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            node_proc.kill()
            fails.append("the node did not end on SIGTERM")
        with open(console, encoding="utf-8", errors="replace") as f:
            out = f.read()
        n.destroy_node()
        rclpy.shutdown()
    if fails:
        print(out[-2000:])
        print(f"FAILED: {fails}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
