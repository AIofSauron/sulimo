"""The FC link: the override/aux configuration, the saved dump, and the poller.

Pure move out of start_sequence.py (2026-09-20). The poller is the one that made
MSP a request/response budget: every RC frame costs an FC serial tick, so the
per-stream rates here are what the telemetry actually gets.
"""
import collections
import glob
import math
import os
import struct
import threading
import time

import numpy as np

from seqlib.clock import mono
from seqlib.consts import (FN_AUX1, HERE, MASK_THROTTLE, MASK_WANTED, MODE_ANGLE, MODE_ARM,
                           MODE_MSP_OVERRIDE, MSPError, MSPTimeout, MSP_ALTITUDE, MSP_ANALOG,
                           MSP_ATTITUDE, MSP_RAW_IMU, MSP_RC, MSP_STATUS, SENSOR_BARO,
                           STICKS_RAW, decode_arming_flags)

# ============================================================ override config
def parse_aux(text):
    """CLI `aux` output -> [(index, mode_id, aux_channel, start, end)] for ranges in use."""
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 6 or parts[0] != "aux":
            continue
        try:
            idx, mode, ch, start, end = (int(p) for p in parts[1:6])
        except ValueError:
            continue
        if end > start:                  # unused slots print as 900 900
            out.append((idx, mode, ch, start, end))
    return out


def check_override_config(mask, aux_ranges, wanted=MASK_WANTED):
    """(ok, detail): the mask is exactly `wanted` (--override-mask), includes throttle,
    and covers neither ARM nor the override switch. The mask indexes receiver channels
    (roll, pitch, throttle, yaw, aux1..), so AUXn is bit 3+n."""
    if mask is None:
        return False, "msp_override_channels_mask not read"
    problems = []
    arm = [r for r in aux_ranges if r[1] == MODE_ARM]
    ovr = [r for r in aux_ranges if r[1] == MODE_MSP_OVERRIDE]
    if not arm:
        problems.append("no ARM range in the aux table")
    if not ovr:
        problems.append("no MSP OVERRIDE range in the aux table")
    for name, ranges in (("ARM", arm), ("MSP OVERRIDE", ovr)):
        for _idx, _mode, ch, _s, _e in ranges:
            if mask & (1 << (FN_AUX1 + ch)):
                problems.append(f"mask covers {name} on AUX{ch + 1}: the Jetson could hold the pilot's switch")
    if not mask & MASK_THROTTLE:
        problems.append("mask does not cover throttle (the altitude loop's only actuator)")
    if mask != wanted and not problems:
        problems.append(f"mask {mask} is not the expected {wanted} (--override-mask); "
                        f"msp/fc_override_mask.py {wanted} sets the FC if needed and re-dumps")
    switches = ", ".join(f"{'ARM' if m == MODE_ARM else 'OVERRIDE'} AUX{c + 1} {s}-{e}"
                         for _i, m, c, s, e in arm + ovr)
    sticks = "+".join(n for n, raw in STICKS_RAW if mask & (1 << raw)) or "no sticks"
    detail = f"mask {mask} (0b{mask:b}: {sticks}); {switches or 'no switches'}"
    return not problems, detail + ("; " + "; ".join(problems) if problems else "")


class FcDumpError(RuntimeError):
    """The FC dump cannot be chosen: a named one is not there, or several exist and none is named."""


def fc_dump_candidates(drone, config_dir=None):
    """every fc_config/<drone>/*/dump_all.txt beside this file (config_dir: another fc_config root), sorted by path"""
    import glob
    return sorted(glob.glob(os.path.join(config_dir or os.path.join(HERE, "fc_config"), drone or "*", "*", "dump_all.txt")))


def _dump_file(value, drone, config_dir=None):
    """a named dump -> the dump_all.txt: the file itself, a folder holding it, or a folder name under fc_config/<drone>/"""
    v = os.path.expanduser(str(value))
    root = os.path.join(config_dir or os.path.join(HERE, "fc_config"), drone or "")
    for c in (v, os.path.join(v, "dump_all.txt"), os.path.join(root, v), os.path.join(root, v, "dump_all.txt")):
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


def resolve_fc_dump(drone, explicit=None, explicit_source="--fc-dump", config_dir=None):
    """(path, source) of the FC dump PREFLIGHT, the throttle path and the sim plant read; (None, None) when the drone has none.

    Never "the newest by folder name" and never a machine file: the dump is NAMED, by --fc-dump (which a run yaml or profile sets as
    its `fc_dump:` key: CLI > run config > profile), or it is the one dump the drone has. Two or more and none named: FcDumpError
    listing them. A named dump that is not there: FcDumpError. (local.yaml's `fc_dump:` fallback was removed 2026-11-20: local.yaml
    holds machine paths only.)"""
    if explicit:
        path = _dump_file(explicit, drone, config_dir)
        if path is None:
            raise FcDumpError(f"{explicit_source}: no FC dump {explicit!r} (a dump_all.txt, its folder, or a folder under fc_config/{drone}/)")
        return path, explicit_source
    found = fc_dump_candidates(drone, config_dir)
    if len(found) > 1:
        raise FcDumpError(f"{len(found)} FC dumps for {drone or 'the drone'} and none is named: " + ", ".join(found)
                          + ". Name one: --fc-dump, or a run yaml's `fc_dump:` (or its `launch: fc_dump:`)")
    return (found[0], "the drone's only dump") if found else (None, None)


# ESKF15_ACC_LAG_S leads the accelerometer by its filter's age (native/eskf/estimator.cpp). The flight profile runs/course.yaml sets 0,
# as 0185 flew (2026-12-06: the real age is unmeasured); the simulator's 0.013 s (runs/gazebo_se3.yaml) is for Betaflight's acc_lpf_hz 10,
# the dump the drones fly (2026-09-22_1_acclpf10). On an FC at acc_lpf_hz 100 (0135) the accelerometer is ~2 ms old and much noisier,
# and the lead's (lag / dt) difference amplifies that noise: a bench replay of 0135 with 0.013 lost the estimate (30 m; with 0, 0.16 m:
# diagnostics/2026-12-06_fusion_ab). So a non-zero lead needs the dump to say the filter it was measured for (0: never refused).
ACC_LAG_LPF_HZ = 10


def dump_acc_lpf_hz(path):
    """the dump's `set acc_lpf_hz = N` (int), or None when it does not set it"""
    import re
    with open(path, encoding="utf-8", errors="replace") as f:
        m = re.search(r"^set acc_lpf_hz = (\d+)", f.read(), re.M)
    return int(m.group(1)) if m else None


def dump_runaway_takeoff(path):
    """the dump's `set runaway_takeoff_prevention = ON|OFF`, or None when absent"""
    import re
    with open(path, encoding="utf-8", errors="replace") as f:
        m = re.search(r"^set runaway_takeoff_prevention = (ON|OFF)\b", f.read(), re.M | re.I)
    return m.group(1).upper() if m else None


def runaway_takeoff_problem(dump_path):
    """None when the dump has `set runaway_takeoff_prevention = OFF` (or no dump); else why it must be OFF.

    Betaflight only deactivates runaway-takeoff prevention after 500 ms with (throttle >= 20% AND sticks >= 15%)
    or throttle >= 40% and low PID sum. Smooth autonomous takeoff/hover sits near 21% throttle with tiny sticks,
    so anti-taz stays armed into COURSE and can hard-disarm the quad in mid-air on an aggressive launch or
    Split-S (as happened on Gimli 0068_auto at tc=1.92 s)."""
    if dump_path is None:
        return None
    val = dump_runaway_takeoff(dump_path)
    if val == "OFF":
        return None
    return (f"the FC dump {dump_path} has runaway_takeoff_prevention = {val or 'unset (default ON)'}: "
            "smooth autonomous hover never deactivates Betaflight anti-taz, which can self-disarm in mid-air on fast launches/Split-S; "
            "in Betaflight CLI run `set runaway_takeoff_prevention = OFF` then `save`, and re-dump with ~/target/msp/fc_backup.py")


def acc_lag_problem(dump_path, acc_lag_s):
    """None when ESKF15_ACC_LAG_S fits the FC dump (no lead, or the dump's acc_lpf_hz is ACC_LAG_LPF_HZ); else why not. No dump
    (a drone without one): None, and the bundle records that none was read."""
    if not acc_lag_s or float(acc_lag_s) <= 0.0 or dump_path is None:
        return None
    hz = dump_acc_lpf_hz(dump_path)
    if hz == ACC_LAG_LPF_HZ:
        return None
    return (f"ESKF15_ACC_LAG_S {float(acc_lag_s):g} s is the accelerometer's age at acc_lpf_hz {ACC_LAG_LPF_HZ}, and the FC dump "
            f"{dump_path} has " + (f"acc_lpf_hz {hz}" if hz is not None else "no `set acc_lpf_hz`") +
            f": set the FC to acc_lpf_hz {ACC_LAG_LPF_HZ} and dump it again, or name the dump it flies (fc_dump:), or set "
            "ESKF15_ACC_LAG_S 0 in the run file (on an FC at acc_lpf_hz 100 the lead amplifies the accelerometer's noise: "
            "diagnostics/2026-12-06_fusion_ab)")


def fc_throttle_path(a):
    """--course-law ohio's term throttle_curve (2026-10-14; NOT flown): the FC's own throttle path from its
    dump (--fc-dump, else the drone's only one: as PREFLIGHT's mask check reads it), with the motor's
    thrust exponent --course-ohio-motor-exp: an aigp.control.fc_throttle.FcThrottlePath, or None when the
    term is off. Raises SystemExit when the term is on and the drone has no dump."""
    # --course-law se3 --course-se3-throttle fc (the default, 2026-11-11): the same path under the geometric tracker,
    # the motor's exponent --course-se3-motor-exp
    se3 = getattr(a, "course_law", None) == "se3" and getattr(a, "course_se3_throttle", "square") == "fc"
    if not se3 and "throttle_curve" not in str(getattr(a, "course_ohio_terms", "") or "").split(","):
        return None
    what = "--course-se3-throttle fc" if se3 else "--course-ohio-terms throttle_curve"
    from aigp.control import fc_throttle
    try:
        path, _ = resolve_fc_dump(a.drone, getattr(a, "fc_dump", None))
    except FcDumpError as e:
        raise SystemExit(f"{what}: {e}") from None
    if path is None:
        raise SystemExit(f"{what} reads the FC's throttle path from its dump, and "
                         f"fc_config/{a.drone}/ has none (--fc-dump" + ("; or --course-se3-throttle square)" if se3 else ")"))
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    try:
        return fc_throttle.from_dump(text, float(a.course_se3_motor_exp if se3 else a.course_ohio_motor_exp),
                                     float(a.hover_throttle), pid_profile=getattr(a, "pid_profile", None),
                                     source=os.path.relpath(path, os.path.dirname(HERE)))
    except (KeyError, ValueError) as e:
        raise SystemExit(f"{what}: {path}: {e}") from None


def read_dump_config(path):
    """(mask, aux_text) from a saved `dump all`; mask None if the file does not set it."""
    import re
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = re.search(r"^set msp_override_channels_mask = (\d+)", text, re.M)
    return (int(m.group(1)) if m else None), text


def angle_with_override(aux_ranges):
    """True when an ANGLE range sits on the override switch's channel and covers its whole
    range, so ANGLE comes on whenever the pilot flips override on (manual stays acro)."""
    ovr = [r for r in aux_ranges if r[1] == MODE_MSP_OVERRIDE]
    ang = [r for r in aux_ranges if r[1] == MODE_ANGLE]
    return any(o[2] == g[2] and g[3] <= o[3] and g[4] >= o[4] for o in ovr for g in ang)


def read_override_config(port, baud):
    """(mask, aux_text) over the Betaflight CLI. Leaving the CLI reboots the FC; waits
    until MSP answers again. The FC must be disarmed and the port free."""
    import fc_cli
    with fc_cli.BetaflightCli(port, baud) as cli:
        mask = cli.get("msp_override_channels_mask")
        aux = cli.command("aux")
    fc_cli.wait_for_msp(port, baud)
    return int(mask), aux


class Poller:
    """One MSP request at a time, each stream at its own rate, the IMU included.

    Betaflight answers one command per serial-task tick (`serial_update_rate_hz`: 2000 on
    Gollum since 2026-09-19, 100 before), and every RC frame the transmitter sends takes
    one too. At 460800 baud one request/reply round trip is ~1 ms, so this sequential
    poller can make ~900 requests/s; the rates below leave most of that free. `imu=0`
    in poll_hz gives the IMU every free request instead of a rate (the old behaviour).
    Values land in `self.last[name] = (t, data)`.
    """

    CMDS = {"imu": MSP_RAW_IMU, "attitude": MSP_ATTITUDE, "altitude": MSP_ALTITUDE, "status": MSP_STATUS,
            "rc": MSP_RC, "battery": MSP_ANALOG}
    DEFAULT_HZ = {"imu": 200.0, "attitude": 50.0, "altitude": 10.0, "status": 5.0, "rc": 10.0, "battery": 2.0}

    def __init__(self, link, on_imu, log, reply_timeout=0.05, poll_hz=None, on_att=None):
        self.link = link
        self.att_hist = collections.deque(maxlen=64)     # (t, roll_deg, pitch_deg): attitude_at()
        self.on_imu = on_imu
        self.on_att = on_att
        self.log = log
        self.reply_timeout = reply_timeout
        # name: (cmd, period_s); imu=0 is not "off" but "every request nothing else is due for"
        hz = dict(self.DEFAULT_HZ, **(poll_hz or {}))
        self.imu_fill = hz["imu"] <= 0
        self.STREAMS = {k: (self.CMDS[k], 1.0 / hz[k]) for k in self.CMDS if hz[k] > 0}
        self.last = {}
        self.next_due = {k: 0.0 for k in self.STREAMS}
        self.ticks = 0
        self.timeouts = 0
        self.msp_errors = 0         # requests the FC rejected: counted, polling goes on (2026-11-18)
        self.io_errors = 0          # serial IO errors: the port is reopened, polling goes on
        self.reopens = 0
        self.imu_n = 0
        self.error = None           # was: the fatal error that stopped the poller; nothing ends it now
        self.link_error = None      # the link error in force (cleared by the next good reply)
        self._rate_win = []
        self._running = False
        self._thread = None
        self._arm_bit = None

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="fc-poll", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def age(self, name, now=None):
        rec = self.last.get(name)
        if rec is None:
            return None
        return (now or mono()) - rec[0]

    def imu_hz(self, window_s=2.0):
        now = mono()
        self._rate_win = [t for t in self._rate_win if now - t <= window_s]
        return len(self._rate_win) / window_s

    def _pick(self, now):
        """The most overdue stream; with nothing due, "imu" if it fills the free requests,
        else None and the time the next one falls due."""
        best, best_due = None, None
        for name, (_cmd, period) in self.STREAMS.items():
            due = self.next_due[name]
            if due <= now and (best is None or due < best_due):
                best, best_due = name, due
        if best is not None:
            self.next_due[best] = max(best_due + self.STREAMS[best][1], now)
            return best, None
        if self.imu_fill:
            return "imu", None
        return None, min(self.next_due.values(), default=now + 0.01)

    def _reconnect(self, seen):
        """Reopen the port, backing off 50 ms .. 1 s, until it is back or the poller is stopped."""
        wait_s = 0.05
        reopen = getattr(self.link, "reopen", None)
        while self._running:
            if reopen is not None and reopen(seen):
                self.reopens += 1
                return
            time.sleep(wait_s)
            wait_s = min(1.0, wait_s * 2)
            seen = getattr(self.link, "generation", 0)
            if reopen is None:
                return

    def _loop(self):
        try:
            self._arm_bit = self.link.arm_bit()
        except Exception:
            self._arm_bit = 0
        while self._running:
            name, next_due = self._pick(mono())
            if name is None:
                time.sleep(max(0.0, next_due - mono()))
                continue
            cmd = MSP_RAW_IMU if name == "imu" else self.STREAMS[name][0]
            t_sent = mono()
            seen = getattr(self.link, "generation", 0)
            try:
                p = self.link.request(cmd, timeout=self.reply_timeout, retries=0)
            except MSPTimeout:
                self.timeouts += 1
                if getattr(self.link, "rx_alive", True) is False:     # the reader has seen the port go
                    self._reconnect(seen)
                continue
            except MSPError as e:                   # the FC rejected this one request: count it, poll on
                self.msp_errors += 1
                self.link_error = e
                continue
            except Exception as e:                  # noqa: BLE001  serial IO (or anything else): reopen, poll on
                self.io_errors += 1
                self.link_error = e
                if isinstance(e, OSError):
                    self._reconnect(seen)
                else:
                    time.sleep(0.01)
                continue
            self.link_error = None
            t = mono()
            self.ticks += 1
            try:
                self._handle(name, p, t, t_sent)
            except Exception as e:      # a decode error must not stop the poller
                self.log.event("warn", f"poller decode {name}: {e!r}")

    def _handle(self, name, p, t, t_sent):
        if name == "imu":
            v = struct.unpack("<9h", p[:18])
            acc, gyr = v[0:3], v[3:6]
            self.last["imu"] = (t, (acc, gyr))
            self.imu_n += 1
            self._rate_win.append(t)
            if self._rate_win[0] < t - 2.5:          # keep ~2 s, not the whole flight
                self._rate_win = [x for x in self._rate_win if x >= t - 2.0]
            self.log.pub("fc_imu", ("t_sent", "ax", "ay", "az", "gx", "gy", "gz"),
                         (t_sent, *acc, *gyr), t)
            self.on_imu(t, acc, gyr)
        elif name == "attitude":
            r, pch, y = struct.unpack("<3h", p[:6])
            d = {"roll_deg": r / 10.0, "pitch_deg": pch / 10.0, "yaw_deg": float(y)}
            self.last["attitude"] = (t, d)
            self.att_hist.append((t, d["roll_deg"], d["pitch_deg"]))
            self.log.pub("fc_attitude", ("roll_deg", "pitch_deg", "yaw_deg"),
                         (d["roll_deg"], d["pitch_deg"], d["yaw_deg"]), t)
            if self.on_att is not None:
                self.on_att(t, d["roll_deg"], d["pitch_deg"])
        elif name == "altitude":
            alt_cm, vario = struct.unpack("<ih", p[:6])
            d = {"alt_m": alt_cm / 100.0, "vario_mps": vario / 100.0}
            self.last["altitude"] = (t, d)
            self.log.pub("fc_altitude", ("alt_m", "vario_mps"), (d["alt_m"], d["vario_mps"]), t)
        elif name == "status":
            d = _parse_status(p, self._arm_bit or 0)
            self.last["status"] = (t, d)
            self.log.pub("fc_status", ("armed", "mode_flags", "arming_disable_flags"),
                         (int(d["armed"]), d["flight_mode_flags"], d["arming_disable_flags"] or 0), t)
        elif name == "rc":
            ch = list(struct.unpack(f"<{len(p) // 2}H", p[: len(p) // 2 * 2]))
            self.last["rc"] = (t, ch)
            self.log.pub("fc_rc", tuple(f"fn{i}" for i in range(len(ch))), tuple(ch), t)
        elif name == "battery":
            d = _parse_analog(p)
            self.last["battery"] = (t, d)
            self.log.pub("fc_battery", ("voltage_v", "amps", "mah"), (d["voltage_v"], d["amps"], d["mah_drawn"]), t)


class NativePoller(Poller):
    """Poller with the FC link's C++ (native/fc_link, --native-fc on): Poller._pick is the
    C++ scheduler's and every reply is decoded in C++; what is kept, published and handed on
    is Poller._handle's, value for value. On a fc_link_native.NativeMSPLink the loop itself
    is the C++ thread (serial_link.cpp PollThread), which hands each reply back here; on any
    other link (the fake FC) it is Poller._loop."""

    def __init__(self, link, on_imu, log, reply_timeout=0.05, poll_hz=None, on_att=None):
        import _fc_link_native as n              # built by native/build.sh fc_link
        import fc_link_native                    # noqa: F401  (MSPError / MSPTimeout for its errors)
        self._n = n
        self._cthread = None
        self._c_error = None
        super().__init__(link, on_imu, log, reply_timeout=reply_timeout, poll_hz=poll_hz, on_att=on_att)
        hz = dict(self.DEFAULT_HZ, **(poll_hz or {}))
        names = list(self.STREAMS)
        self._names = names
        self._sched = n.PollSched([(k, self.STREAMS[k][0]) for k in names], [float(hz[k]) for k in names],
                                  self.imu_fill)

    # Poller.__init__ sets these; with the C++ loop running they are its counters
    @property
    def next_due(self):
        return self._sched.next_due if hasattr(self, "_sched") else self.__dict__.get("_next_due0", {})

    @next_due.setter
    def next_due(self, v):
        self.__dict__["_next_due0"] = v          # Poller.__init__'s zeros; the scheduler starts from the same

    @property
    def ticks(self):
        return self._cthread.ticks if self._cthread is not None else self.__dict__.get("_ticks", 0)

    @ticks.setter
    def ticks(self, v):
        self.__dict__["_ticks"] = v

    @property
    def timeouts(self):
        return self._cthread.timeouts if self._cthread is not None else self.__dict__.get("_timeouts", 0)

    @timeouts.setter
    def timeouts(self, v):
        self.__dict__["_timeouts"] = v

    @property
    def link_error(self):
        """The link error in force: the C++ loop's (cleared by its next good reply), else Poller's."""
        if self._cthread is not None:
            if not self._cthread.error:
                return None
            kind, _, msg = self._cthread.error.partition(": ")
            return MSPError(msg) if kind == "MSPError" else OSError(msg)
        return self.__dict__.get("_link_error")

    @link_error.setter
    def link_error(self, v):
        self.__dict__["_link_error"] = v

    @property
    def error(self):
        return self.__dict__.get("_error")          # never set since 2026-11-18: no link error ends the poller

    @error.setter
    def error(self, v):
        self.__dict__["_error"] = v

    @property
    def msp_errors(self):
        return self._cthread.msp_errors if self._cthread is not None else self.__dict__.get("_msp_errors", 0)

    @msp_errors.setter
    def msp_errors(self, v):
        self.__dict__["_msp_errors"] = v

    @property
    def io_errors(self):
        return self._cthread.io_errors if self._cthread is not None else self.__dict__.get("_io_errors", 0)

    @io_errors.setter
    def io_errors(self, v):
        self.__dict__["_io_errors"] = v

    @property
    def reopens(self):
        return self._cthread.reopens if self._cthread is not None else self.__dict__.get("_reopens", 0)

    @reopens.setter
    def reopens(self, v):
        self.__dict__["_reopens"] = v

    def start(self):
        import fc_link_native
        if not isinstance(self.link, fc_link_native.NativeMSPLink):
            return super().start()
        self._running = True
        self._cthread = self._n.PollThread(self.link._c, self._sched, float(self.reply_timeout))
        self._cthread.start()
        # the replies are handled here, on a daemon Python thread, never on the C++ loop's: the
        # interpreter's shutdown then treats it as it treated the flown Poller's thread
        self._thread = threading.Thread(target=self._c_handler, name="fc-poll", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._running = False
        if self._cthread is not None:
            self._cthread.stop()
            if self._thread is not None:
                self._thread.join(timeout=1.0)          # Poller.stop's join
        else:
            super().stop()

    def _c_handler(self):
        """The C++ loop's replies, in order, through Poller._loop's tail."""
        c = self._cthread
        while True:
            batch = c.next_replies(0.2)
            for index, p, t, t_sent in batch:
                self._c_reply(index, p, t, t_sent)
            if not batch and not c.running:
                return

    def _c_reply(self, index, p, t, t_sent):
        """One reply from the C++ loop: Poller._loop's tail."""
        if self._arm_bit is None:
            self._arm_bit = max(0, self._cthread.arm_bit)
        name = "imu" if index < 0 else self._names[index]
        try:
            self._handle(name, p, t, t_sent)
        except Exception as e:      # a decode error must not stop the poller
            self.log.event("warn", f"poller decode {name}: {e!r}")

    def _pick(self, now):
        return self._sched.pick(now)

    def _handle(self, name, p, t, t_sent):
        n = self._n
        if name == "imu":
            acc, gyr = n.decode_imu(p)
            self.last["imu"] = (t, (acc, gyr))
            self.imu_n += 1
            self._rate_win.append(t)
            if self._rate_win[0] < t - 2.5:          # keep ~2 s, not the whole flight
                self._rate_win = [x for x in self._rate_win if x >= t - 2.0]
            self.log.pub("fc_imu", ("t_sent", "ax", "ay", "az", "gx", "gy", "gz"),
                         (t_sent, *acc, *gyr), t)
            self.on_imu(t, acc, gyr)
        elif name == "attitude":
            r, pch, y = n.decode_attitude(p)
            d = {"roll_deg": r, "pitch_deg": pch, "yaw_deg": y}
            self.last["attitude"] = (t, d)
            self.att_hist.append((t, d["roll_deg"], d["pitch_deg"]))
            self.log.pub("fc_attitude", ("roll_deg", "pitch_deg", "yaw_deg"),
                         (d["roll_deg"], d["pitch_deg"], d["yaw_deg"]), t)
            if self.on_att is not None:
                self.on_att(t, d["roll_deg"], d["pitch_deg"])
        elif name == "altitude":
            alt, vario = n.decode_altitude(p)
            d = {"alt_m": alt, "vario_mps": vario}
            self.last["altitude"] = (t, d)
            self.log.pub("fc_altitude", ("alt_m", "vario_mps"), (d["alt_m"], d["vario_mps"]), t)
        elif name == "status":
            d = n.decode_status(p, self._arm_bit or 0)
            self.last["status"] = (t, d)
            self.log.pub("fc_status", ("armed", "mode_flags", "arming_disable_flags"),
                         (int(d["armed"]), d["flight_mode_flags"], d["arming_disable_flags"] or 0), t)
        elif name == "rc":
            ch = n.decode_rc(p)
            self.last["rc"] = (t, ch)
            self.log.pub("fc_rc", tuple(f"fn{i}" for i in range(len(ch))), tuple(ch), t)
        elif name == "battery":
            d = n.decode_battery(p)
            self.last["battery"] = (t, d)
            self.log.pub("fc_battery", ("voltage_v", "amps", "mah"), (d["voltage_v"], d["amps"], d["mah_drawn"]), t)


def _parse_status(p, arm_bit):
    cycle_us, i2c, sensors, mode_flags, pid = struct.unpack_from("<HHHIB", p, 0)
    out = {"sensor_flags": sensors, "flight_mode_flags": mode_flags, "pid_profile": pid,
           "arming_disable_flags": None, "arming_disable_reasons": []}
    i = 11
    if len(p) >= i + 2:
        i += 2
    i += 2
    if len(p) > i:
        i += 1 + p[i]
    if len(p) > i:
        i += 1
    if len(p) >= i + 4:
        flags = struct.unpack_from("<I", p, i)[0]
        out["arming_disable_flags"] = flags
        out["arming_disable_reasons"] = decode_arming_flags(flags)
    out["armed"] = bool(mode_flags & (1 << arm_bit))
    return out


def _parse_analog(p):
    vbat_dv, mah, rssi, amps_ca = struct.unpack_from("<BHHh", p, 0)
    volts = vbat_dv / 10.0
    if len(p) >= 9:
        volts = struct.unpack_from("<H", p, 7)[0] / 100.0
    return {"voltage_v": volts, "mah_drawn": mah, "amps": amps_ca / 100.0}
