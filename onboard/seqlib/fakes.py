"""The fakes: a pilot, an FC link, and two gate sources.

Pure move out of start_sequence.py (2026-09-20). These are what --fake flies:
the whole phase machine, arming, guards and logging run unchanged against them,
which is why test_start_sequence.py's 31 scenarios are the only end-to-end test
the stack has.
"""
import math
import struct
import threading
import time

import numpy as np

from seqlib.clock import mono
from seqlib.link import _parse_analog, _parse_status
from seqlib.consts import (ACC_1G, AUX_HIGH, AUX_LOW, FN_AUX1, FN_THROTTLE, G, IDX_AUX1,
                           IDX_PITCH, IDX_ROLL, IDX_THROTTLE, IDX_YAW, MASK_WANTED,
                           MSPTimeout, MSP_ALTITUDE, MSP_ANALOG, MSP_ATTITUDE, MSP_RAW_IMU,
                           MSP_RC, MSP_RC_TUNING, MSP_STATUS, RC_MID, RC_MIN, SENSOR_BARO,
                           decode_arming_flags, mspmod)

# ============================================================ fake FC =======
class FakePilot:
    """The pilot's transmitter, scripted against the sequence's phases. Each rule
    (phase, seconds into that phase, action) fires once per entry into the phase, so a
    script repeats for every flight of a session."""

    SCENARIOS = {
        "none": [],
        "normal": [("WAIT_ARM", 1.0, "arm"), ("ARMED_IDLE", 1.0, "override_on"),
                   ("WAIT_DISARM", 1.0, "disarm"), ("WAIT_DISARM", 1.0, "override_off")],
        "handback": [("WAIT_ARM", 1.0, "arm"), ("ARMED_IDLE", 1.0, "override_on"),
                     ("HOVER", 0.5, "override_off"), ("HANDBACK", 2.0, "disarm")],
        "disarm_mid": [("WAIT_ARM", 1.0, "arm"), ("ARMED_IDLE", 1.0, "override_on"),
                       ("HOVER", 0.5, "disarm"), ("HOVER", 0.5, "override_off")],
        "override_first": [("WAIT_ARM", 0.5, "override_on"), ("WAIT_ARM", 1.5, "arm"),
                           ("ARMED_IDLE", 4.0, "disarm"), ("ARMED_IDLE", 4.0, "override_off")],
        "manual": [("PREFLIGHT", 0.5, "arm"), ("ARMED_IDLE", 3.0, "disarm")],
        "arm_early": [("PREFLIGHT", 0.5, "arm"), ("ARMED_IDLE", 1.0, "override_on"),
                      ("WAIT_DISARM", 1.0, "disarm"), ("WAIT_DISARM", 1.0, "override_off")],
        "handback_reengage": [("WAIT_ARM", 1.0, "arm"), ("ARMED_IDLE", 1.0, "override_on"),
                              ("HOVER", 0.5, "override_off"), ("HANDBACK", 1.0, "override_on"),
                              ("WAIT_DISARM", 1.0, "disarm"), ("WAIT_DISARM", 1.0, "override_off")],
        # override off while still on the pad (RAMP), then on again: must stay down (2026-09-22)
        "handback_pad": [("WAIT_ARM", 1.0, "arm"), ("ARMED_IDLE", 1.0, "override_on"),
                         ("RAMP", 0.3, "override_off"), ("HANDBACK", 1.0, "override_on"),
                         ("WAIT_DISARM", 1.0, "disarm"), ("WAIT_DISARM", 1.0, "override_off")],
        "armed_at_start": [("BOOT_ARMED", 2.0, "disarm"), ("WAIT_ARM", 1.0, "arm"),
                           ("ARMED_IDLE", 1.0, "override_on"), ("WAIT_DISARM", 1.0, "disarm"),
                           ("WAIT_DISARM", 1.0, "override_off")],
    }

    def __init__(self, scenario):
        self.rules = self.SCENARIOS[scenario]
        self.fired = set()

    def actions(self, phase, t_phase, now):
        out = []
        for i, (ph, delay, action) in enumerate(self.rules):
            key = (i, t_phase)
            if ph == phase and now - t_phase >= delay and key not in self.fired:
                self.fired.add(key)
                out.append(action)
        return out


class FakeLink:
    """An in-process stand-in for MSPLink: enough of Betaflight to run every phase.

    Level board with MEMS dither, a barometer, a CRSF-style radio driven by a
    FakePilot (ARM on AUX1, MSP OVERRIDE on AUX5), MSP override applied to the
    channels in `mask` while the override switch is on and the MSP stream is fresh,
    MSP_RC read back in function order, and an altitude that follows the effective
    throttle around the hover throttle. Runs on any OS (no pty).

    As measured on Bilbo 2026-09-16 (override_check.py and logger runs 0007, 0009, 0011):
    with override on, the FC holds the last MSP frame however old it is; if no MSP frame
    has arrived since boot it flags RX_FAILSAFE within 0.4 s and failsafe DROPs (disarms)
    about 5 s later.
    """

    AUX_ARM, AUX_OVERRIDE, AUX_ANGLE = 0, 4, 3        # 0-based AUX indices

    def __init__(self, hover_throttle=0.38, pilot=None, phase_fn=None, mask=MASK_WANTED,
                 start_armed=False, tilt_s=0.0, angle_mode="always", thrust_map_exp=1.0):
        self.hover_throttle = hover_throttle
        self.thrust_map_exp = thrust_map_exp    # thrust ~ throttle^exp (2 on Frodo, run 0023)
        self.angle_mode = angle_mode            # always | override | off
        self.rx_failsafe_t = None
        self.failsafe = False
        self.pilot = pilot or FakePilot("none")
        self.phase_fn = phase_fn
        self.mask = mask
        self.t_open = mono()
        self.tilt_s = tilt_s
        self.radio = [RC_MID, RC_MID, RC_MIN, RC_MID] + [AUX_LOW] * 12     # raw AETR order
        self.radio[IDX_AUX1 + self.AUX_ANGLE] = AUX_HIGH
        self.msp = None
        self.msp_t = 0.0
        self.armed = False
        if start_armed:
            self.radio[IDX_AUX1 + self.AUX_ARM] = AUX_HIGH
            self.armed = True
        self.z_up = 0.0
        self.vz_up = 0.0
        self.a_up = 0.0
        self.t_last = mono()
        self.rx_frames = 0
        self.tx_frames = 0
        self.crc_errors = 0
        self.arming_disabled = False
        self._lock = threading.Lock()
        self._boxes = ["ARM", "ANGLE", "HORIZON", "MSP OVERRIDE", "BEEPER"]
        self._next_reply = mono()
        self._msp_bit = 1 << mspmod.ARMING_DISABLE_FLAGS.index("MSP")

    def override_on(self):
        return self.radio[IDX_AUX1 + self.AUX_OVERRIDE] >= 1700

    def rc_data(self):
        """rcData in function order: the radio, with the receiver channels in the mask from
        the last MSP frame while the override switch is on (however old the frame is)."""
        raw = list(self.radio)
        if self.msp is not None and self.override_on():
            for r in range(min(16, len(self.msp))):
                if self.mask & (1 << r):
                    raw[r] = self.msp[r]
        fn = [raw[IDX_ROLL], raw[IDX_PITCH], raw[IDX_YAW], raw[IDX_THROTTLE]] + raw[IDX_AUX1:]
        return fn

    # -- the pilot and the physics, advanced on every request ------------------------
    def _step(self):
        now = mono()
        if self.phase_fn is not None:
            phase, t_phase = self.phase_fn()
            for action in self.pilot.actions(phase, t_phase, now):
                if action == "arm":
                    self.radio[IDX_AUX1 + self.AUX_ARM] = AUX_HIGH
                elif action == "disarm":
                    self.radio[IDX_AUX1 + self.AUX_ARM] = AUX_LOW
                elif action == "override_on":
                    self.radio[IDX_AUX1 + self.AUX_OVERRIDE] = AUX_HIGH
                elif action == "override_off":
                    self.radio[IDX_AUX1 + self.AUX_OVERRIDE] = AUX_LOW
        rc = self.rc_data()
        if self.override_on() and self.msp is None:
            self.rx_failsafe_t = self.rx_failsafe_t or now
            if self.armed and now - self.rx_failsafe_t > 5.0:
                self.failsafe = True
        else:
            self.rx_failsafe_t = None
        arm_hi = rc[FN_AUX1 + self.AUX_ARM] >= 1600
        if self.failsafe:
            self.armed = False
            if not arm_hi:
                self.failsafe = False
        elif arm_hi and not self.armed and not self.arming_disabled and rc[FN_THROTTLE] <= RC_MIN + 50:
            self.armed = True
        elif not arm_hi and self.armed:
            self.armed = False
        dt = min(now - self.t_last, 0.1)
        self.t_last = now
        thr = (rc[FN_THROTTLE] - RC_MIN) / 1000.0
        a_up = 0.0
        if self.armed and thr > 0.08:
            a_up = G * ((thr / self.hover_throttle) ** self.thrust_map_exp - 1.0) - 0.8 * self.vz_up
        elif self.z_up > 0.0:
            a_up = -G                    # disarmed in the air: it falls
        if self.z_up <= 0.0 and a_up < 0.0:
            a_up, self.vz_up = 0.0, 0.0
        self.vz_up += a_up * dt
        self.z_up = max(0.0, self.z_up + self.vz_up * dt)
        self.a_up = a_up                        # felt by the fake accelerometer

    def open(self):
        return self

    def close(self):
        pass

    @property
    def is_open(self):
        return True

    def send(self, cmd, payload=b""):
        self.tx_frames += 1
        if cmd == mspmod.MSP_SET_RAW_RC:
            n = len(payload) // 2
            with self._lock:
                self.msp = list(struct.unpack(f"<{n}H", payload[: 2 * n]))
                self.msp_t = mono()

    def set_raw_rc(self, channels):
        self.send(mspmod.MSP_SET_RAW_RC, struct.pack(f"<{len(channels)}H", *channels))

    def request(self, cmd, payload=b"", timeout=None, retries=2):
        # Pace replies like the real link: ~1 ms a round trip at 460800 baud with the FC's
        # serial task at 2000 Hz (Gollum, 2026-09-19; it was 10 ms at the old 100 Hz task).
        with self._lock:
            wait = self._next_reply - mono()
            self._next_reply = max(self._next_reply, mono()) + 0.001
        if wait > 0:
            time.sleep(wait)
        self.rx_frames += 1
        with self._lock:
            self._step()
            n = lambda s: np.random.normal(0.0, s)     # noqa: E731
            tilted = mono() - self.t_open < self.tilt_s
            if cmd == MSP_RAW_IMU:
                # at-rest noise is at the quantisation level on the real sensor (METHOD 4.2);
                # 3 counts here tripped the ESKF's 0.15 m/s2 rest gate a few times a second.
                # Motors running (armed): the wideband residual the FC's filters leave, sized
                # so the ESKF's rest detector (0.15 m/s2, 1.15 deg/s over 0.5 s) flickers on
                # the pad the way it does on Frodo at idle (run 0021: at_rest 47 %) -- which
                # is what the pad ZUPT (Estimator.on_pad) is for. 5 counts = 0.10 m/s2, 8 =
                # 0.5 deg/s; the in-band flight figures of METHOD 4.2 are 3x smaller
                vib_a, vib_w = (5.0, 8.0) if self.armed else (1.5, 0.8)       # counts (512/g, 16.4/deg/s)
                rect = 0.12 if self.armed else 0.0            # m/s2, the vibration rectification in z (vibration bias model)
                az = ACC_1G * (1.0 + (self.a_up - rect) / G) + n(vib_a)   # specific force up = g + a_up
                acc = (int(n(vib_a)), int(n(vib_a)), int(az))
                gyr = (int(n(vib_w)), int(n(vib_w)), int(n(vib_w)))
                return struct.pack("<9h", *acc, *gyr, 0, 0, 0)
            if cmd == MSP_ATTITUDE:
                return struct.pack("<3h", int(n(2)) + (200 if tilted else 0), int(n(2)), 0)
            if cmd == MSP_ALTITUDE:
                return struct.pack("<ih", int(self.z_up * 100), int(self.vz_up * 100))
            if cmd == MSP_ANALOG:
                return struct.pack("<BHHhH", 164, 350, 99, 512, 1640)
            if cmd == MSP_RC:
                rc = self.rc_data()
                return struct.pack(f"<{len(rc)}H", *rc)
            if cmd == mspmod.MSP_BOXNAMES:
                raise MSPTimeout("MSP_BOXNAMES is a jumbo frame on the real FC; msp.py cannot read it")
            if cmd == mspmod.MSP_BOXIDS:
                return bytes([0, 1, 2, 50, 13])
            if cmd == MSP_RC_TUNING:
                # this FC's rateprofile 0 (onboard/fc_config dump): BETAFLIGHT rates,
                # rc_rate 55/55/57, super rate 75/75/70, expo 0, limits 1998
                return (bytes([55, 0, 75, 75, 70, 0, 54, 68]) + struct.pack("<H", 1650)
                        + bytes([0, 57, 55, 0, 0, 100]) + struct.pack("<3H", 1998, 1998, 1998) + bytes([0]))
            if cmd == MSP_STATUS or cmd == mspmod.MSP_STATUS_EX:
                angle = self.angle_mode == "always" or (self.angle_mode == "override" and self.override_on())
                flags = ((1 << 0 if self.armed else 0) | (1 << 1 if angle else 0)
                         | (1 << 3 if self.override_on() else 0))
                sensors = 1 | SENSOR_BARO | (1 << 5)
                dis = self._msp_bit if self.arming_disabled else 0
                return (struct.pack("<HHHIB", 312, 0, sensors, flags, 2)     # PID profile 2, as flown
                        + struct.pack("<H", 21) + struct.pack("<H", 125)
                        + bytes([0]) + bytes([26]) + struct.pack("<I", dis) + bytes([0]))
            if cmd == mspmod.MSP_SET_ARMING_DISABLED:
                self.arming_disabled = bool(payload[0]) if payload else True
                return b""
            return b""

    # the MSPLink helpers the sequence calls
    def status(self):
        return _parse_status(self.request(MSP_STATUS), arm_bit=0)

    def set_arming_disabled(self, disabled, disable_runaway_takeoff=False):
        self.request(mspmod.MSP_SET_ARMING_DISABLED, bytes([1 if disabled else 0, 0]))

    def arm_bit(self):
        return 0

    def cli_config(self):
        """What `read_override_config` returns on the real FC."""
        aux = ("aux 0 0 0 1600 2100 0 0\n"
               + (f"aux 1 1 {self.AUX_ANGLE} 1300 2100 0 0\n" if self.angle_mode == "always" else
                  f"aux 1 1 {self.AUX_OVERRIDE} 1700 2100 0 0\n" if self.angle_mode == "override" else "")
               + f"aux 2 50 {self.AUX_OVERRIDE} 1700 2100 0 0\n"
               + "aux 3 0 0 900 900 0 0")
        return self.mask, aux






# ============================================================ poller ========
class FakeGateSource:
    """Sightings of a gate at a fixed world pose, seen from the ESTIMATE (not a truth:
    the fake link has no horizontal plant), at `hz`, delivered `latency_s` late with a
    little noise. Exercises the GATE_HOLD plumbing -- latch, rewind, the log, the
    phases -- on the laptop and in dry runs; the toy-plant test (test_gate_hold.py)
    is where the fusion is checked against a truth."""

    def __init__(self, p_gate, n_gate, hz=30.0, latency_s=0.10, noise_frac=0.01, seed=0, partial=False):
        import gate_hold
        self.gh = gate_hold
        self.p_gate = np.asarray(p_gate, float)
        n = np.asarray(n_gate, float)
        self.n_gate = n / max(np.linalg.norm(n), 1e-9)
        self.period, self.latency, self.noise_frac = 1.0 / hz, float(latency_s), float(noise_frac)
        self.rng = np.random.default_rng(seed)
        self.t_next = None
        self.queue = []
        # --gate-fake-partial: report every sighting as a COMPLETE partial fit (method
        # 'partial', a horizontal edge seen), the pad-at-2.5 m case, so the latch on
        # partial fits (--gate-latch-partial) runs on the fake link
        self.partial = bool(partial)

    def poll(self, now, est):
        """Capture at `now` from the estimate, return the sightings whose latency has elapsed."""
        if self.t_next is None:
            self.t_next = now
        if now >= self.t_next:
            self.t_next = max(self.t_next + self.period, now - self.period)
            with est.lock:
                p, R = est.e.p.copy(), est.e.R
            rel = R.T @ (self.p_gate - p)
            r = float(np.linalg.norm(rel))
            if rel[0] > 0.3:
                pos = rel + self.rng.normal(size=3) * self.noise_frac * r
                n = self.n_gate if float((p - self.p_gate) @ self.n_gate) >= 0.0 else -self.n_gate   # toward the camera
                s = self.gh.Sighting(now, accepted=True, reason="ok", method="partial" if self.partial else "fake",
                                     pos_body=pos, normal_body=R.T @ n, reproj_px=0.5, has_height=True)
                self.queue.append((now + self.latency, s))
        out = [x for td, x in self.queue if td <= now]
        self.queue = [(td, x) for td, x in self.queue if td > now]
        return out


class FakeMapGateSource:
    """The map's openings seen from the ESTIMATE, for --gate-map on the laptop: every
    opening within `max_range_m` and `half_fov_deg` of the nose, PnP noise 1 %, one
    frame per period delivered `latency_s` late, as (t_cap, [Sighting], det_ms)."""

    def __init__(self, gates, hz=30.0, latency_s=0.10, noise_frac=0.01, max_range_m=25.0, half_fov_deg=35.0, seed=0):
        import map_fusion
        self.mf, self.gates = map_fusion, gates
        self.period, self.latency, self.noise_frac = 1.0 / hz, float(latency_s), float(noise_frac)
        self.max_range, self.half_fov = float(max_range_m), math.radians(half_fov_deg)
        self.rng = np.random.default_rng(seed)
        self.t_next = None
        self.queue = []
        self.n_frames = self.n_sightings = 0
        self.ms_last = 0.0
        self.outage = None          # (t0, t1) monotonic s: frames in it carry no sighting (--fake-vision-drop)
        self.n_dropped = 0

    def poll(self, now, est):
        if self.t_next is None:
            self.t_next = now
        if now >= self.t_next:
            self.t_next = max(self.t_next + self.period, now - self.period)
            with est.lock:
                p, R = est.e.p.copy(), est.e.R
            ss = []
            gates = self.gates
            if self.outage is not None and self.outage[0] <= now < self.outage[1]:
                gates, self.n_dropped = (), self.n_dropped + 1
            for i, g in enumerate(gates):
                rel = R.T @ (g["p"] - p)
                r = float(np.linalg.norm(rel))
                if rel[0] <= 0.3 or r > self.max_range or abs(math.atan2(rel[1], rel[0])) > self.half_fov:
                    continue
                n_w = g["axis"] * (1.0 if float((p - g["p"]) @ g["axis"]) > 0 else -1.0)   # toward the drone
                ss.append(self.mf.Sighting(now, rel + self.rng.normal(size=3) * self.noise_frac * r, R.T @ n_w,
                                           reproj_px=0.5, area_px=2.0e6 / max(r * r, 1.0), method="fake",
                                           frame=self.n_frames, det=i, point="mid"))   # the map's own centre: no face to move
            self.n_frames += 1
            self.n_sightings += len(ss)
            if ss:
                self.queue.append((now + self.latency, (now, ss, 0.0, None)))
        out = [x for td, x in self.queue if td <= now]
        self.queue = [(td, x) for td, x in self.queue if td > now]
        return out
