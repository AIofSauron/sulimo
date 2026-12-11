#!/usr/bin/env python3
"""Flight logger for system identification: everything the drone reports, on one clock.

Runs on the Jetson during manual (RC) flights. Polls the Betaflight flight controller
over MSP, records the camera, and writes one directory per run with a self-describing
binary topic log (``flight.aigplog``, see ``topic_log.py``): every record stamped on
CLOCK_MONOTONIC -- the same clock ``frame-timestamps.py`` uses -- so FC samples and
camera frames line up without any conversion. CSV is an offline export
(``export_aigplog.py``), or ``--csv`` for a run that should write both.

Read-only towards the FC: it never sends MSP_SET_RAW_RC and never touches arming,
so the pilot flies from the radio exactly as they would without it.

    ./sysid_logger.py                       # settings from sysid_logger.yaml beside this file
    ./sysid_logger.py --name hover1         # suffix for the run directory
    ./sysid_logger.py --no-camera           # FC telemetry only
    ./sysid_logger.py --exposure-ms 3 --hz attitude=25 --hz imu=50 --hz rc=25
                                            # pin the camera exposure and the attitude/IMU/RC
                                            # rates for this run (also turns each --hz stream on)
    ./sysid_logger.py --camera-test         # videotestsrc instead of the camera (no hardware)
    ./sysid_logger.py --split-on-disarm     # one run directory per flight (see below)
    ./sysid_logger.py --armed-only          # service mode: a run per flight, arm to disarm,
                                            # with the seconds before the arm (pre-roll)
    Ctrl-C, SIGTERM or --duration stops it; summary.md is written on the way out.

Unattended use: run it from boot as a service (autolog.sh / sysid-logger.service) with
--armed-only. Nothing is written while the FC is disarmed; the logger keeps the last
output.preroll_s of IMU, status and encoded video in memory. When the FC arms, a new run
directory is opened and the pre-roll is written first (video from the keyframe before the
window), then the flight; when the FC has been disarmed for output.stop_delay_s the run
is finished (camera EOS so the .mkv gets its index, binary log trailer, summary.md) and
the logger goes back to waiting. Every flight is its own folder; nothing but memory is
touched between flights. The older --split-on-disarm mode logs continuously and cuts a
new directory at each disarm instead.

Run directories are named <NNNN>_<YYYYmmdd_HHMMSS>[_name], NNNN counting up from the
highest already present, so they sort by flight order even though the board's clock
restarts on every boot.

Settings live in ``sysid_logger.yaml`` (link, output, poll rates, streams, camera).
A few command-line flags override single keys; ``--help`` lists them.

The run directory
-----------------
    flight.aigplog  the binary topic log: one topic per FC stream, the camera frames and
                    the events, each record with a monotonic timestamp and a sequence
    camera.mkv      the encoded video
    meta.yaml       FC identity, a snapshot of its configuration, conventions, settings used
    summary.md      achieved rates, counts, errors, events -- written at exit
    blackbox_pairing.md  the arm/disarm anchors for pairing a Betaflight Blackbox log
    *.csv           only with --csv (or output.write_csv): one CSV per stream, events.csv,
                    camera.csv, in the layout export_aigplog.py produces offline

Topics in flight.aigplog
    fc_imu          MSP_RAW_IMU         every free tick  accel, gyro, mag, raw FC counts
    fc_attitude     MSP_ATTITUDE        stream_hz        Betaflight's roll/pitch/yaw estimate, deg
    fc_rc           MSP_RC              stream_hz        the pilot's sticks as the FC sees them, us
    fc_motor        MSP_MOTOR           stream_hz        motor outputs, 1000..2000
    fc_status       MSP_STATUS          stream_hz        armed, flight modes, loop time, arming blockers
    fc_esc          MSP_MOTOR_TELEMETRY stream_hz        per-motor RPM/temp/V/A (needs DShot or ESC telemetry)
    fc_battery      MSP_ANALOG          stream_hz        pack voltage, current, mAh, RSSI
    fc_altitude     MSP_ALTITUDE        stream_hz        baro altitude and vario (zero without a baro)
    fc_gps          MSP_RAW_GPS         stream_hz        off by default; no GPS on this airframe
    camera_frame    one record per frame: capture timestamp on the same monotonic clock
    event           arm / disarm, mode changes, link stalls, streams given up on, camera events
    run_metadata    the meta.yaml content as JSON, so a copied .aigplog is self-contained
    By default every stream the airframe has is on (poll.streams); only fc_gps is off (no GPS on Gollum).
    For a piloted flight use manual_flight.py: one command, every stream, the flight's camera, one folder per flight.

Every FC record carries ``seq, rtt_ms`` beside its timestamp: the tick (request slot) the
record belongs to, and how long the reply took after the request was written. The
timestamp is the monotonic time the reply arrived on the Jetson. The FC samples a value
when it *parses* the request, so the true sample instant lies between ``t - rtt_ms`` and
``t``, roughly one reply's wire time (24 bytes is ~2 ms at 115200) before ``t``. Each
tick carries exactly one request, so ``seq`` is unique across all the FC topics of a run.

How polling is scheduled: Betaflight services MSP from a 100 Hz serial task and answers
ONE command per tick per port (msp_serial.c: "process one command at a time so as not
to block"), whatever the baud and however many requests are already queued. The link is
therefore worth about 100 replies per second in total, and this logger spends them as a
schedule. Each tick one request goes out; the next is not written until the reply (or
``link.reply_timeout_s``) is back, so the loop is paced by the FC itself and never queues
up behind it, and never faster than ``poll.tick_hz`` either. ``poll.stream_hz`` gives
every stream a requested rate: those streams take a tick whenever they are due (earliest
deadline first) and the IMU, requested at 0, takes every tick the others leave free,
about 44 Hz with the defaults (every stream on). Lower the other rates for more IMU. A second MSP UART
would double the budget; Betaflight's blackbox is the kHz record when you need one.

Units and conventions (also written into meta.yaml)
---------------------------------------------------
    imu       raw counts in the FC's board frame after sensor alignment. Betaflight 4.4
              sends accel scaled to 512 counts per g and the gyro as raw sensor counts:
              gyroRateDps() divides the filtered rate by the sensor scale, so for the
              2000 deg/s range one count is 2000/32768 = 0.061 deg/s, i.e. 16.4 counts
              per deg/s (measured 15.9 to 16.8 against d(attitude)/dt, METHOD 3.4).
              Board frame: x forward, y left, z up (METHOD 3.4).
    attitude  roll/pitch in degrees (FC sends 0.1 deg steps), yaw 0..360 degrees.
    rc        MSP_RC is in Betaflight *function* order: roll, pitch, yaw, throttle,
              aux1.. regardless of rcmap. (rcmap maps raw receiver channels onto those
              functions; MSP_RC reports the already-mapped rcData[].) Wiggle each stick
              before take-off and watch the status line to be sure.
    motor     MSP_MOTOR, 1000..2000; DShot values are mapped into that range by the FC.
    esc       rpm is mechanical (pole count applied), invalid_pct is the DShot
              telemetry error rate, volt / amp in V / A, temp in C.
    t_mono_s  seconds on CLOCK_MONOTONIC (time.monotonic() on Linux).
              wall clock = t_mono_s + meta.clocks.realtime_minus_monotonic_s

Sys-id note: Betaflight's own blackbox (onboard flash or SD card, up to the PID loop
rate) is the higher-rate record of gyro, setpoint and motor output, when the FC has
it. This log is what the *Jetson* sees, on the Jetson's clock; it is the dataset the
onboard estimator is tuned on. Run both when you can and align them on arm/disarm.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
import platform
import shutil
import signal
import socket
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "msp"))
sys.path.insert(0, HERE)

import run_dirs  # noqa: E402

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    sys.exit(f"sysid_logger needs PyYAML ({exc}).\n"
             "  sudo apt install python3-yaml    or:  pip3 install pyyaml")

try:
    import serial
    import msp
    from msp import MSPError, MSPLink, MSPTimeout, decode_arming_flags, decode_sensor_flags
except ImportError as exc:  # pragma: no cover
    sys.exit(f"sysid_logger needs msp/msp.py beside it ({exc}); looked in {HERE}/msp")

if not hasattr(MSPLink, "request_batch"):  # pragma: no cover
    sys.exit("this msp.py predates MSPLink.request_batch(); update msp/msp.py on the drone")

try:
    from topic_log import AsyncTopicLogger
except ImportError as exc:  # pragma: no cover
    sys.exit(f"sysid_logger needs topic_log.py beside it ({exc}); sync onboard/ to the drone")

__version__ = "1.1"

DEFAULT_CONFIG = os.path.join(HERE, "sysid_logger.yaml")

# Settings used when a key is missing from the YAML (and the YAML's own defaults).
DEFAULTS = {
    "link": {"port": "/dev/ttyTHS1", "baud": 460800, "msp_v2": False, "reply_timeout_s": 0.03,
             "stall_stop_s": 5.0, "reconnect_every_s": 2.0},
    "output": {"dir": "~/flightlogs", "name": "",
               "binary": True, "binary_file": "flight.aigplog", "queue_records": 16384,
               "write_csv": False, "flush_every_s": 1.0, "fsync_every_s": 2.0,
               "split_on_disarm": False, "split_delay_s": 3.0,
               "armed_only": False, "preroll_s": 10.0, "stop_delay_s": 1.5},
    "poll": {
        "tick_hz": 100,
        "stream_hz": {"imu": 0, "attitude": 10, "rc": 20, "motor": 5, "status": 5,
                      "esc": 5, "battery": 5, "altitude": 2, "gps": 1},
        # EVERYTHING the airframe has is recorded (Neel 2026-11-25: "It should always record
        # everything. That should be the default."): the timed streams take 52 of the link's
        # ~100 replies/s and the IMU fills the rest (~44 Hz achieved). GPS is off: Gollum has no GPS
        # module. sysid_logger.yaml says why each rate is what it is.
        "streams": {"imu": True, "attitude": True, "rc": True, "motor": True, "status": True,
                    "esc": True, "battery": True, "altitude": True, "gps": False},
    },
    "camera": {
        "enabled": True, "sensor_id": 0, "width": 1920, "height": 1080, "fps": 30,
        "bitrate_kbps": 8000, "flip": 0, "pipeline": "",
        "argus_props": ("exposuretimerange='2000000 2000000' gainrange='1 16' ispdigitalgainrange='1 4' "
                        "aeantibanding=0 tnr-mode=0 ee-mode=0"),
        "tap": False, "tap_width": 0,       # raw BGR frames for a detector (start_sequence --gate-source camera)
    },
    "console": {"status_line_every_s": 1.0, "status_line": True, "quiet": False},
    "blackbox": {"expected": True},
}

# More of the FC's configuration, read once at start into meta.yaml's fc_config_raw_hex (Betaflight 4.4 msp_protocol.h; every
# one an "out message", a GET: the FC changes nothing when asked). With the commands above they are what MSP can say of the
# setup a flight flew with: modes on the switches, ports, battery and meters, arming, failsafe, blackbox, loop rates, sensors,
# simplified tuning, and the blackbox flash's fill. The full CLI `dump all` is not read: the CLI over this port stops MSP and
# its `exit` reboots the FC; the team's saved dumps are onboard/fc_config/<drone>/.
EXTRA_CONFIG_READS = (
    ("battery_config", 32), ("mode_ranges", 34), ("board_alignment", 38), ("current_meter_config", 40),
    ("serial_config", 54), ("voltage_meter_config", 56), ("arming_config", 61), ("dataflash_summary", 70),
    ("failsafe_config", 75), ("blackbox_config", 80), ("advanced_config", 90), ("sensor_config", 96),
    ("battery_state", 130), ("simplified_tuning", 140), ("status_ex", 150),
)
# MSP commands that write a setting, act (reboot, erase, calibrate, arm-disable) or fly. This logger sends none of them;
# snapshot_config refuses one and the tests hold every request the fake FC sees to that.
MSP_NEVER_SENT = frozenset({11, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 57, 60, 62, 68, 72, 76, 78, 81, 83, 85, 87,
                            89, 91, 93, 95, 97, 98, 99, 141, 181, 182, 183, 185, 186, 188} | set(range(200, 240))
                           | {242, 243, 244, 245, 246, 248, 249, 250, 251, 252, 255})   # 240 ACC_TRIM, 241, 247 RTC, 253/254 are GETs


def decode_dataflash_summary(p):
    """MSP_DATAFLASH_SUMMARY: flags u8 (bit 0 ready, bit 1 supported), sectors u32, total bytes u32, used bytes u32."""
    if len(p) < 13:
        return None
    flags, sectors, total, used = struct.unpack_from("<BIII", p)
    return {"ready": bool(flags & 1), "supported": bool(flags & 2), "sectors": sectors,
            "total_bytes": total, "used_bytes": used}


def flight_camera(camera_cfg=None, camera_fps=0):
    """The camera section a flight runs: DEFAULTS["camera"], then sysid_logger.yaml's camera:, then autonomy.yaml's
    camera: (`camera_cfg`), then a run's camera_fps when > 0. tools/ros2/bundle.py (the ROS 2 graph's vision.camera),
    start_sequence.py and manual_flight.py all take it from here, so a recording and a flight see the same frames."""
    cam = dict(DEFAULTS["camera"])
    try:
        with open(DEFAULT_CONFIG, encoding="utf-8") as f:
            cam.update((yaml.safe_load(f) or {}).get("camera") or {})
    except OSError:
        pass
    cam.update(camera_cfg or {})
    if camera_fps and camera_fps > 0:
        cam["fps"] = int(camera_fps)
    return cam


RATES_TYPES = {0: "BETAFLIGHT", 1: "RACEFLIGHT", 2: "KISS", 3: "ACTUAL", 4: "QUICK"}
RC_FUNCTION_LETTERS = "AERT12345678"


def now():
    """Seconds on the run's clock: CLOCK_MONOTONIC on Linux, shared with frame-timestamps.py."""
    return time.monotonic()


# --------------------------------------------------------------------------------------
# Payload decoders. Each returns (column_names, values) or None for a payload it cannot
# read. Column names carry units so the CSVs read without the docstring. A decoder must
# return the same python type per column on every call: the binary log fixes a topic's
# field types from the first record it sees (int, float, bool or text).
# --------------------------------------------------------------------------------------
IMU_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "mag_x", "mag_y", "mag_z"]
ATT_COLS = ["roll_deg", "pitch_deg", "yaw_deg"]
BATT_COLS = ["voltage_v", "current_a", "mah_drawn", "rssi"]
ALT_COLS = ["altitude_m", "vario_m_s"]
GPS_COLS = ["fix", "num_sat", "lat_deg", "lon_deg", "altitude_m", "ground_speed_m_s", "ground_course_deg"]
STATUS_COLS = ["armed", "modes", "flight_mode_flags", "loop_time_us", "cpu_load_pct", "i2c_errors",
               "sensor_flags", "sensors", "pid_profile", "arming_disable_flags", "arming_disable_reasons"]


def decode_imu(p):
    if len(p) < 18:
        return None
    return IMU_COLS, list(struct.unpack_from("<9h", p))


def decode_attitude(p):
    if len(p) < 6:
        return None
    roll, pitch, yaw = struct.unpack_from("<3h", p)
    return ATT_COLS, [roll / 10.0, pitch / 10.0, float(yaw)]


def decode_rc(p):
    n = len(p) // 2
    if n < 4:
        return None
    cols = ["roll_us", "pitch_us", "yaw_us", "throttle_us"] + [f"aux{i}_us" for i in range(1, n - 3)]
    return cols, list(struct.unpack_from(f"<{n}H", p))


def decode_motor(p):
    n = min(8, len(p) // 2)
    if n < 1:
        return None
    return [f"motor{i + 1}" for i in range(n)], list(struct.unpack_from(f"<{n}H", p))


def decode_esc(p):
    """MSP_MOTOR_TELEMETRY: count, then per motor rpm u32, invalid u16 (0.01 %), temp u8,
    voltage u16 (0.01 V), current u16 (0.01 A), consumption u16 (mAh)."""
    if not p:
        return None
    n = p[0]
    if len(p) < 1 + 13 * n:
        return None
    cols, vals = [], []
    for i in range(n):
        rpm, inv, temp, volt, cur, mah = struct.unpack_from("<IHBHHH", p, 1 + 13 * i)
        m = i + 1
        cols += [f"rpm{m}", f"invalid_pct{m}", f"temp_c{m}", f"volt{m}", f"amp{m}", f"mah{m}"]
        vals += [rpm, inv / 100.0, temp, volt / 100.0, cur / 100.0, mah]
    return cols, vals


def decode_battery(p):
    if len(p) < 7:
        return None
    volts = p[0] / 10.0
    mah, rssi, amps = struct.unpack_from("<HHh", p, 1)
    if len(p) >= 9:
        volts = struct.unpack_from("<H", p, 7)[0] / 100.0
    return BATT_COLS, [volts, amps / 100.0, mah, rssi]


def decode_altitude(p):
    if len(p) < 6:
        return None
    alt_cm, vario = struct.unpack_from("<ih", p)
    return ALT_COLS, [alt_cm / 100.0, vario / 100.0]


def decode_gps(p):
    if len(p) < 16:
        return None
    fix, sats, lat, lon, alt, spd, crs = struct.unpack_from("<BBiiHHH", p)
    return GPS_COLS, [fix, sats, lat / 1e7, lon / 1e7, float(alt), spd / 100.0, crs / 10.0]


def parse_status(p):
    """MSP_STATUS fields, tolerant of the trailing fields moving between releases."""
    if len(p) < 11:
        return None
    cycle_us, i2c, sensors, mode_flags, pid_profile = struct.unpack_from("<HHHIB", p, 0)
    load = None
    arming = None
    i = 11
    if len(p) >= i + 2:
        load = struct.unpack_from("<H", p, i)[0]
        i += 2
    i += 2                       # gyro cycle time, unused
    if len(p) > i:
        i += 1 + (p[i] & 0x0F)   # extended flight mode flags: count byte + that many bytes
    if len(p) > i:
        i += 1                   # arming disable flag count
    if len(p) >= i + 4:
        arming = struct.unpack_from("<I", p, i)[0]
    return {"loop_time_us": cycle_us, "i2c_errors": i2c, "sensor_flags": sensors,
            "flight_mode_flags": mode_flags, "pid_profile": pid_profile,
            "cpu_load_pct": load, "arming_disable_flags": arming}


def make_status_decoder(arm_bit, box_names):
    def decode_status(p):
        st = parse_status(p)
        if st is None:
            return None
        flags = st["flight_mode_flags"]
        modes = "|".join(box_names[b] if b < len(box_names) else f"BIT{b}"
                         for b in range(32) if flags & (1 << b))
        arming = st["arming_disable_flags"]
        reasons = "|".join(decode_arming_flags(arming)) if arming is not None else ""
        # -1 where a short (older-firmware) payload has no such field, so the column
        # stays an integer whichever reply comes first.
        return STATUS_COLS, [
            int(bool(flags & (1 << arm_bit))), modes, flags, st["loop_time_us"],
            -1 if st["cpu_load_pct"] is None else st["cpu_load_pct"], st["i2c_errors"],
            st["sensor_flags"], "|".join(decode_sensor_flags(st["sensor_flags"])),
            st["pid_profile"], -1 if arming is None else arming, reasons,
        ]
    return decode_status


# -- one-shot configuration decoders (best effort; raw bytes are kept alongside) --------
def decode_rx_map(p):
    rcmap = list(p)
    n = max(len(rcmap), max(rcmap) + 1) if rcmap else 0
    letters = ["?"] * n
    for func, chan in enumerate(rcmap):
        if func < len(RC_FUNCTION_LETTERS) and chan < n:
            letters[chan] = RC_FUNCTION_LETTERS[func]
    return {"rcmap": "".join(letters),
            "raw_channel_for": {"roll": rcmap[0] if len(rcmap) > 0 else None,
                                "pitch": rcmap[1] if len(rcmap) > 1 else None,
                                "yaw": rcmap[2] if len(rcmap) > 2 else None,
                                "throttle": rcmap[3] if len(rcmap) > 3 else None}}


def decode_rc_tuning(p):
    def u8(i):
        return p[i] if len(p) > i else None

    def u16(i):
        return struct.unpack_from("<H", p, i)[0] if len(p) >= i + 2 else None

    rt = u8(22)
    return {
        "rates_type": RATES_TYPES.get(rt, rt),
        "rc_rate": {"roll": u8(0), "pitch": u8(12), "yaw": u8(11)},
        "rc_expo": {"roll": u8(1), "pitch": u8(13), "yaw": u8(10)},
        "rate": {"roll": u8(2), "pitch": u8(3), "yaw": u8(4)},
        "rate_limit_dps": {"roll": u16(16), "pitch": u16(18), "yaw": u16(20)},
        "tpa_rate": u8(5), "tpa_breakpoint": u16(8),
        "throttle_mid": u8(6), "throttle_expo": u8(7),
        "throttle_limit_type": u8(14), "throttle_limit_percent": u8(15),
        "note": "Betaflight 4.4/4.5 MSP_RC_TUNING layout. rc_rate, rc_expo and rate are the "
                "Configurator values x100. Raw bytes are in config_raw.rc_tuning.",
    }


def decode_motor_config(p):
    if len(p) < 6:
        return None
    lo, hi, mincmd = struct.unpack_from("<HHH", p)
    return {"min_throttle": lo, "max_throttle": hi, "min_command": mincmd,
            "motor_count": p[6] if len(p) > 6 else None,
            "motor_pole_count": p[7] if len(p) > 7 else None,
            "dshot_telemetry": bool(p[8]) if len(p) > 8 else None,
            "esc_sensor": bool(p[9]) if len(p) > 9 else None}


# --------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------
class CsvStream:
    """A CSV whose header is fixed by the first row written. Later rows are padded or
    truncated to it, so a firmware that changes its channel count mid-run cannot skew
    the columns. With ``enabled=False`` nothing is written; the object still counts rows
    (the status line and summary read ``rows``) and remembers the columns."""

    def __init__(self, path, enabled=True):
        self.path = path
        self.enabled = bool(enabled) and path is not None
        self.fh = None
        self.writer = None
        self.cols = None
        self.rows = 0
        self.lock = threading.Lock()

    def write(self, cols, values):
        with self.lock:
            if self.cols is None:
                self.cols = list(cols)
                if self.enabled:
                    self.fh = open(self.path, "w", newline="", buffering=1 << 16)
                    self.writer = csv.writer(self.fh)
                    self.writer.writerow(self.cols)
            if self.writer is not None:
                n = len(self.cols)
                if len(values) != n:
                    values = (list(values) + [""] * n)[:n]
                self.writer.writerow(values)
            self.rows += 1

    def record(self, cols):
        """Count a row without building its CSV form (CSV output off)."""
        with self.lock:
            if self.cols is None:
                self.cols = list(cols)
            self.rows += 1

    def flush(self, sync=False):
        with self.lock:
            if self.fh is None:
                return
            self.fh.flush()
            if sync:
                try:
                    os.fsync(self.fh.fileno())
                except OSError:
                    pass

    def close(self):
        with self.lock:
            if self.fh is not None:
                self.fh.close()
                self.fh = None


def fmt(v):
    """Shortest exact text for a value: 16.52 stays 16.52, not 16.520000."""
    return repr(v) if isinstance(v, float) else v


def fmt_t(t):
    """Timestamps at microsecond resolution."""
    return f"{t:.6f}"


class Events:
    """The run's events: kept in memory for summary.md, echoed to the console, published
    to the binary log, optionally a CSV. With run_dir None (no run open) they are only
    echoed."""

    def __init__(self, run_dir, echo, write_csv=True, topic_log=None):
        self.csv = CsvStream(os.path.join(run_dir, "events.csv") if run_dir else None, enabled=write_csv)
        self.items = []
        self.echo = echo
        self.topic_log = topic_log

    def add(self, event, detail="", t=None):
        t = now() if t is None else t
        self.items.append((t, event, detail))
        if self.csv.enabled:
            self.csv.write(["t_mono_s", "event", "detail"], [fmt_t(t), event, detail])
        else:
            self.csv.record(["t_mono_s", "event", "detail"])
        if self.topic_log is not None:
            self.topic_log.publish("event", ["event", "detail"], [str(event), str(detail)],
                                   timestamp_ns=round(t * 1e9))
        if self.echo:
            print(f"  [{t:.3f}] {event} {detail}".rstrip(), flush=True)


class PrerollRing:
    """The last ``horizon_s`` of records, kept in memory while no run is open, so the
    seconds before an arm (the still period the estimator seeds from) can be written at
    the front of the next run. Same ``publish`` signature as AsyncTopicLogger, so streams
    and the camera feed it without knowing."""

    def __init__(self, horizon_s):
        self.horizon_ns = int(float(horizon_s) * 1e9)
        self.items = collections.deque()
        self.lock = threading.Lock()

    def publish(self, topic, fields, values, timestamp_ns=None):
        t = time.monotonic_ns() if timestamp_ns is None else int(timestamp_ns)
        with self.lock:
            self.items.append((t, str(topic), tuple(fields), tuple(values)))
            cutoff = t - self.horizon_ns
            while self.items and self.items[0][0] < cutoff:
                self.items.popleft()
        return True

    def drain(self, topic_log, t_from_ns):
        """Publish every record at or after t_from_ns into topic_log, in time order.
        Returns (count, span_s)."""
        with self.lock:
            items = sorted((it for it in self.items if it[0] >= t_from_ns), key=lambda it: it[0])
        n = 0
        for t, topic, fields, values in items:
            try:
                topic_log.publish(topic, fields, values, timestamp_ns=t)
                n += 1
            except ValueError:
                pass                      # a schema the run already fixed differently; skip
        span = (items[-1][0] - items[0][0]) / 1e9 if len(items) > 1 else 0.0
        return n, span


# --------------------------------------------------------------------------------------
# Streams
# --------------------------------------------------------------------------------------
class Stream:
    """One MSP command and its CSV.

    ``hz`` is the requested rate. A stream with ``hz > 0`` is *timed*: the scheduler
    hands it a tick every ``period_s`` seconds. ``hz == 0`` makes it a *filler*: it
    gets every tick no timed stream is due for, which is how the IMU runs as fast as
    the link allows.
    """
    GIVE_UP_AFTER_REJECTS = 3
    GIVE_UP_AFTER_TIMEOUTS = 10     # consecutive, and only while other streams are answering

    def __init__(self, name, cmd, decode, hz, run_dir, write_csv=True, topic_log=None, ring=None):
        self.name = name
        self.cmd = cmd
        self.decode = decode
        self.hz = max(0.0, float(hz))
        self.period_s = 1.0 / self.hz if self.hz > 0 else None
        self.next_due = 0.0         # seconds on the run clock; timed streams only
        self.csv = CsvStream(os.path.join(run_dir, f"{name}.csv") if run_dir else None, enabled=write_csv)
        self.topic_log = topic_log
        self.ring = ring            # pre-roll ring, fed whether or not a run is open
        self.topic = f"fc_{name}"
        self.topic_fields = None    # fixed by the first record, like the CSV header
        self.schema_mismatch = 0    # records padded/truncated to the first schema
        self.timeouts = 0
        self.consecutive_timeouts = 0
        self.rejects = 0
        self.malformed = 0
        self.disabled = None        # reason, once given up on
        self.last = None            # last decoded values
        self.rows_at_tick = 0

    @property
    def filler(self):
        return self.period_s is None

    @property
    def deadline(self):
        """Latest time this stream should be served without falling behind its rate."""
        return self.next_due + 0.5 * self.period_s

    def handle(self, reply, t_sent, seq, events, others_answering=True):
        """Record one reply (or its absence). Returns the decoded values or None.

        ``others_answering`` says whether some stream got a reply recently. A stream that
        misses ``GIVE_UP_AFTER_TIMEOUTS`` replies in a row while the FC is demonstrably
        talking is a command this firmware ignores; it is dropped so its timeouts stop
        costing the other streams ticks. A silent FC disables nothing.
        """
        if reply is None:
            self.timeouts += 1
            self.consecutive_timeouts = self.consecutive_timeouts + 1 if others_answering else 0
            if self.consecutive_timeouts >= self.GIVE_UP_AFTER_TIMEOUTS:
                self.disabled = (f"no reply {self.consecutive_timeouts} times in a row while other "
                                 "streams answered (command ignored by this firmware?)")
                events.add("stream_disabled", f"{self.name}: {self.disabled}")
            return None
        self.consecutive_timeouts = 0
        payload, ok, t_recv = reply
        if not ok:
            self.rejects += 1
            if self.rejects >= self.GIVE_UP_AFTER_REJECTS:
                self.disabled = "rejected by the FC (command not supported by this firmware)"
                events.add("stream_disabled", f"{self.name}: {self.disabled}")
            return None
        decoded = self.decode(payload)
        if decoded is None:
            self.malformed += 1
            return None
        cols, values = decoded
        rtt_ms = (t_recv - t_sent) * 1e3
        if self.csv.enabled:
            self.csv.write(["seq", "t_mono_s", "rtt_ms"] + cols,
                           [seq, fmt_t(t_recv), f"{rtt_ms:.2f}"] + [fmt(v) for v in values])
        else:
            self.csv.record(["seq", "t_mono_s", "rtt_ms"] + cols)
        if self.ring is not None:
            self.ring.publish(self.topic, ["seq", "rtt_ms"] + cols, [seq, rtt_ms] + list(values),
                              timestamp_ns=round(t_recv * 1e9))
        if self.topic_log is not None:
            self._publish(["seq", "rtt_ms"] + cols, [seq, rtt_ms] + list(values), t_recv, events)
        self.last = dict(zip(cols, values))
        return self.last

    def _publish(self, fields, values, t, events):
        """One topic record. The topic's fields are fixed by the first record; a payload
        that changes the column count (an RC channel count, an ESC count) is padded or
        truncated to it, as the CSV is. Nothing raised here may reach the poll loop."""
        if self.topic_fields is None:
            self.topic_fields = list(fields)
        elif fields != self.topic_fields:
            n = len(self.topic_fields)
            values = (list(values) + [0] * n)[:n]
            fields = self.topic_fields
            self.schema_mismatch += 1
            if self.schema_mismatch == 1:
                events.add("stream_schema_changed", f"{self.name}: reply columns changed mid-run; "
                           "records are fitted to the first schema")
        try:
            self.topic_log.publish(self.topic, fields, values, timestamp_ns=round(t * 1e9))
        except Exception as exc:
            self.schema_mismatch += 1
            if self.schema_mismatch == 1:
                events.add("stream_warning", f"{self.name}: not logged to the binary log: "
                           f"{type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------------------
class EncodedRing:
    """The last ``horizon_s`` of encoded video frames, so a run's file can start before the
    arm. Kept from the last keyframe at or before the horizon, so whatever is written out
    is decodable from its first frame. Entries: (pts_ns, dts_ns|None, duration_ns,
    keyframe, bytes, frame_index)."""

    def __init__(self, horizon_s):
        self.horizon_ns = int(float(horizon_s) * 1e9)
        self.items = collections.deque()
        self.bytes = 0

    def add(self, item):
        self.items.append(item)
        self.bytes += len(item[4])
        cutoff = item[0] - self.horizon_ns
        while True:
            # Drop the head only if a keyframe at or before the cutoff follows it, so the
            # oldest kept entry is always the keyframe that starts the horizon.
            nxt = None
            for i in range(1, len(self.items)):
                it = self.items[i]
                if it[0] > cutoff:
                    break
                if it[3]:
                    nxt = i
                    break
            if nxt is None:
                break
            for _ in range(nxt):
                self.bytes -= len(self.items[0][4])
                self.items.popleft()

    def from_pts(self, pts_from_ns):
        """Entries from the last keyframe at or before pts_from (else the first keyframe)."""
        start = None
        for i, it in enumerate(self.items):
            if it[3] and it[0] <= pts_from_ns:
                start = i
        if start is None:
            for i, it in enumerate(self.items):
                if it[3]:
                    start = i
                    break
        return list(self.items)[start:] if start is not None else []


class VideoWriter:
    """One camera.mkv for one run: an appsrc fed with already-encoded frames (the pre-roll
    from the ring, then live), EOS on close so matroskamux writes its index. Timestamps are
    rebased so the file starts at zero; ``t0_pts`` maps file time back to capture PTS."""

    def __init__(self, Gst, path, caps):
        self.Gst = Gst
        self.path = path
        name = caps.get_structure(0).get_name() if caps is not None else ""
        parser = "h264parse ! " if name == "video/x-h264" else ""
        self.pipeline = Gst.parse_launch(
            f"appsrc name=src format=time is-live=false do-timestamp=false block=true "
            f"max-bytes={64 << 20} ! {parser}matroskamux ! filesink location={path}")
        self.src = self.pipeline.get_by_name("src")
        if caps is not None:
            self.src.set_property("caps", caps)
        self.bus = self.pipeline.get_bus()
        self.pipeline.set_state(Gst.State.PLAYING)
        self.t0_pts = None
        self.first_frame = None
        self.frames = 0
        self.preroll_frames = 0
        self.errors = 0
        self.closed = False

    def push(self, item, preroll=False):
        pts, dts, dur, key, data, frame = item
        Gst = self.Gst
        if self.t0_pts is None:
            self.t0_pts = min(pts, dts) if dts is not None else pts
            self.first_frame = frame
        buf = Gst.Buffer.new_wrapped(bytes(data))
        buf.pts = pts - self.t0_pts
        buf.dts = (dts - self.t0_pts) if dts is not None else Gst.CLOCK_TIME_NONE
        buf.duration = dur if dur is not None else Gst.CLOCK_TIME_NONE
        if not key:
            buf.set_flags(Gst.BufferFlags.DELTA_UNIT)
        if self.src.emit("push-buffer", buf) == Gst.FlowReturn.OK:
            self.frames += 1
            if preroll:
                self.preroll_frames += 1
        else:
            self.errors += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        Gst = self.Gst
        try:
            self.src.emit("end-of-stream")
            self.bus.timed_pop_filtered(5 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
        finally:
            self.pipeline.set_state(Gst.State.NULL)

    def size_bytes(self):
        return os.path.getsize(self.path) if os.path.exists(self.path) else 0


class CameraCapture:
    """The camera, captured and encoded continuously from startup; frames go to an
    in-memory ring and, while a run is open, to that run's VideoWriter.

    Timestamps as in frame-timestamps.py: the capture element attaches the frame
    boundary's timestamp (latched in hardware by the VI) as the buffer PTS and
    ``pipeline.base_time + pts`` is CLOCK_MONOTONIC. An ``identity`` element named
    ``stamp`` sits right after the source so its handoff signal sees every buffer before
    the encoder; it produces one ``camera_frame`` record per frame (index = frames since
    capture start). The encoder emits one access unit per input frame, in order, so the
    k-th encoded buffer is frame k; it is stored with the capture PTS of frame k (encoders
    are free to shift their output timestamps, x264enc does by an hour), and the file is
    written with those capture times rebased to zero. A run's meta.yaml holds
    ``video_first_frame``, the record index of the file's first frame.

    Every keyframe is an IDR (``idrinterval`` = ``iframeinterval``): SPS/PPS come only with
    an IDR, and the encoder's default of one IDR per 256 frames left the pre-roll starting
    on a plain I-frame that the parser dropped up to the next IDR -- 136-226 frames gone
    from the front of camera.mkv on 0092/0094/0097/0098 (2026-09-19).

    ``tap`` (cfg): a second branch off a ``tee`` after the stamp delivers raw BGRx
    frames to ``appsink name=tap`` (``leaky`` queue, one buffer: the newest frame wins,
    the encoder branch is never held up), scaled to ``tap_width`` px wide when > 0.
    ``take_tap(timeout)`` hands the newest one to a consumer as (pts_ns, t_mono_s, BGR
    ndarray) -- the gate detector in start_sequence.py --gate-source camera. Same PTS
    as the encoded frame, so a sighting's capture time is on the FC log's clock.
    """

    DEFAULT_PIPELINE = (
        "nvarguscamerasrc sensor-id={sensor_id} {argus_props} ! "
        "video/x-raw(memory:NVMM),width={width},height={height},framerate={fps}/1,format=NV12 ! "
        "identity name=stamp silent=true ! "
        "nvvidconv flip-method={flip} ! video/x-raw(memory:NVMM),format=NV12 ! "
        "nvv4l2h264enc bitrate={bitrate_bps} insert-sps-pps=true iframeinterval={fps} idrinterval={fps} ! "
        "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
        "appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false"
    )
    TEST_PIPELINE_H264 = (
        "videotestsrc is-live=true pattern=ball ! "
        "video/x-raw,format=I420,width={width},height={height},framerate={fps}/1 ! "
        "identity name=stamp silent=true ! "
        "x264enc key-int-max={fps} tune=zerolatency speed-preset=ultrafast bitrate={bitrate_kbps} ! "
        "h264parse config-interval=-1 ! video/x-h264,stream-format=byte-stream,alignment=au ! "
        "appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false"
    )
    TEST_PIPELINE_JPEG = (
        "videotestsrc is-live=true pattern=ball ! "
        "video/x-raw,format=I420,width={width},height={height},framerate={fps}/1 ! "
        "identity name=stamp silent=true ! jpegenc ! "
        "appsink name=sink emit-signals=true sync=false max-buffers=16 drop=false"
    )

    def __init__(self, cfg, events, preroll_s, test_source=False, record_ring=None):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        self.Gst = Gst
        Gst.init(None)

        self.events = events
        self.record_ring = record_ring      # every camera_frame record, for the next run's pre-roll
        self.topic_log = None               # the open run's log, while there is one
        self.csv = CsvStream(None, enabled=False)
        self.ring = EncodedRing(preroll_s + 1.5)
        self.lock = threading.Lock()
        self.writer = None
        self.caps = None
        self.frames = 0                     # stamp handoffs since start (= camera_frame index)
        self.encoded = 0
        self.no_pts = 0
        self.frames_at_tick = 0
        self.prev_pts = None
        self.base = 0
        self.clock_domain = "unknown"
        self.clock_delta_ms = None
        self._pts_by_frame = collections.OrderedDict()   # capture PTS of recent stamped frames
        self.running = False
        self.failed = None

        template = cfg["pipeline"]
        if not template:
            if test_source:
                template = (self.TEST_PIPELINE_H264 if Gst.ElementFactory.find("x264enc")
                            else self.TEST_PIPELINE_JPEG)
            else:
                template = self.DEFAULT_PIPELINE
        if cfg.get("tap"):
            tw = int(cfg.get("tap_width") or 0)
            th = int(round(tw * int(cfg["height"]) / float(cfg["width"]))) if tw > 0 else 0
            template = self.with_tap(template, tw, th, test_source)
        self.desc = template.format(
            sensor_id=cfg["sensor_id"], width=cfg["width"], height=cfg["height"], fps=cfg["fps"],
            bitrate_bps=int(cfg["bitrate_kbps"]) * 1000, bitrate_kbps=int(cfg["bitrate_kbps"]),
            flip=cfg["flip"], argus_props=cfg["argus_props"] or "",
        )
        self.pipeline = Gst.parse_launch(self.desc)
        stamp = self.pipeline.get_by_name("stamp")
        sink = self.pipeline.get_by_name("sink")
        if stamp is None or sink is None:
            raise RuntimeError("camera pipeline must contain `identity name=stamp` right after the "
                               "source and end in `appsink name=sink emit-signals=true`")
        stamp.connect("handoff", self._on_frame)
        sink.connect("new-sample", self._on_sample)
        self._tap = None                    # (pts_ns, t_mono_s, ndarray BGR): the newest tapped frame
        self._tap_cv = threading.Condition()
        self.tapped = self.tap_dropped = 0
        tap = self.pipeline.get_by_name("tap")
        if tap is not None:
            tap.connect("new-sample", self._on_tap)
        self.bus = self.pipeline.get_bus()

    STAMP = "identity name=stamp silent=true ! "

    @classmethod
    def with_tap(cls, template, tap_width, tap_height, test_source):
        """Insert the raw-frame branch: a tee after the stamp, the encoder on one side, a
        one-buffer leaky queue to a BGRx appsink on the other (scaled when tap_width > 0;
        nvvidconv scales on the hardware, the test source through videoscale)."""
        if cls.STAMP not in template:
            raise RuntimeError("camera tap: the pipeline has no `identity name=stamp` to tee after")
        conv = "videoconvert ! videoscale ! video/x-raw,format=BGRx" if test_source else "nvvidconv flip-method={flip} ! video/x-raw,format=BGRx"
        scale = f",width={tap_width},height={tap_height}" if tap_width > 0 else ""
        branch = (" split. ! queue leaky=downstream max-size-buffers=1 ! " + conv + scale +
                  " ! appsink name=tap emit-signals=true sync=false max-buffers=1 drop=true")
        return template.replace(cls.STAMP, cls.STAMP + "tee name=split ! queue max-size-buffers=4 ! ", 1) + branch

    # -- lifecycle ---------------------------------------------------------------------
    def start(self):
        Gst = self.Gst
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("camera pipeline failed to start; run it under gst-launch-1.0 "
                               f"to see why:\n  {self.desc}")
        if self.pipeline.get_state(5 * Gst.SECOND)[0] != Gst.StateChangeReturn.SUCCESS:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("camera pipeline did not reach PLAYING within 5 s "
                               "(camera busy? only one client gets Argus)")
        self.base = self.pipeline.get_base_time()
        clk = self.pipeline.get_clock()
        if clk is not None:
            gst_now = clk.get_time()
            mono = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            real = time.clock_gettime_ns(time.CLOCK_REALTIME)
            d_mono, d_real = abs(gst_now - mono), abs(gst_now - real)
            if min(d_mono, d_real) > 1_000_000_000:
                self.clock_domain = "custom"
            else:
                self.clock_domain = "monotonic" if d_mono < d_real else "realtime"
            self.clock_delta_ms = min(d_mono, d_real) / 1e6
        self.running = True
        self.events.add("camera_started", f"clock={self.clock_domain} base_ns={self.base}")
        if self.clock_domain not in ("monotonic", "unknown"):
            self.events.add("camera_warning", f"pipeline clock is {self.clock_domain}, not monotonic: "
                            "the camera_frame timestamps are NOT on the FC log's clock")

    def stop(self):
        Gst = self.Gst
        self.detach_writer()
        self.running = False
        self.pipeline.set_state(Gst.State.NULL)
        self.events.add("camera_stopped", f"{self.frames} frames")

    # -- per run -----------------------------------------------------------------------
    def attach_writer(self, run_dir, t_from_mono, write_csv=False):
        """Start this run's camera.mkv with everything in the ring from the keyframe at
        or before t_from_mono, then every live frame. Returns the VideoWriter."""
        with self.lock:
            self.csv = CsvStream(os.path.join(run_dir, "camera.csv"), enabled=write_csv)
            writer = VideoWriter(self.Gst, os.path.join(run_dir, "camera.mkv"), self.caps)
            pts_from = int(t_from_mono * 1e9) - self.base if self.base else 0
            for item in self.ring.from_pts(pts_from):
                writer.push(item, preroll=True)
            self.writer = writer
        return writer

    def detach_writer(self):
        """EOS this run's file; returns the writer (frames, first_frame, t0) or None."""
        with self.lock:
            writer, self.writer = self.writer, None
            csv_stream, self.csv = self.csv, CsvStream(None, enabled=False)
        if writer is not None:
            writer.close()
        csv_stream.close()
        return writer

    def t_mono_of_pts(self, pts):
        return (self.base + pts) / 1e9 if self.base else None

    # -- GStreamer threads ---------------------------------------------------------------
    def _on_frame(self, _element, buf):
        t_cb = now()
        pts = buf.pts
        if pts == self.Gst.CLOCK_TIME_NONE:
            self.no_pts += 1
            return
        if not self.base:
            # Frames can flow before start() has returned from get_state(); the base
            # time is valid as soon as the pipeline is PLAYING, so read it here.
            self.base = self.pipeline.get_base_time()
            if not self.base:
                self.no_pts += 1
                return
        t_mono = (self.base + pts) / 1e9
        dt_ms = (pts - self.prev_pts) / 1e6 if self.prev_pts is not None else 0.0
        self.prev_pts = pts
        frame = self.frames
        with self.lock:
            self._pts_by_frame[frame] = pts
            while len(self._pts_by_frame) > 240:
                self._pts_by_frame.popitem(last=False)
            csv_stream, ring, log = self.csv, self.record_ring, self.topic_log
        cols = ["frame", "pts_ns", "t_mono_s", "t_handoff_s", "dt_ms", "latency_ms"]
        if csv_stream.enabled:
            csv_stream.write(cols, [frame, pts, fmt_t(t_mono), fmt_t(t_cb), f"{dt_ms:.3f}",
                                    f"{(t_cb - t_mono) * 1e3:.2f}"])
        fields = ["frame", "pts_ns", "t_handoff_s", "dt_ms", "latency_ms"]
        values = [frame, int(pts), float(t_cb), float(dt_ms), float((t_cb - t_mono) * 1e3)]
        # publish() only takes a lock and a put_nowait: the pipeline never waits on disk.
        if ring is not None:
            ring.publish("camera_frame", fields, values, timestamp_ns=round(t_mono * 1e9))
        if log is not None:
            log.publish("camera_frame", fields, values, timestamp_ns=round(t_mono * 1e9))
        self.frames += 1

    def _on_tap(self, sink):
        """The raw branch: keep only the newest frame; a consumer that is slower than
        the camera sees the latest picture, never a backlog."""
        import numpy as np
        Gst = self.Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        caps = sample.get_caps().get_structure(0)
        w, h = caps.get_value("width"), caps.get_value("height")
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            arr = np.frombuffer(info.data, dtype=np.uint8)
            stride = len(arr) // h
            img = arr[:stride * h].reshape(h, stride)[:, :w * 4].reshape(h, w, 4)[:, :, :3].copy()
        finally:
            buf.unmap(info)
        pts = buf.pts
        t_mono = self.t_mono_of_pts(pts) if pts != Gst.CLOCK_TIME_NONE else None
        with self._tap_cv:
            if self._tap is not None:
                self.tap_dropped += 1
            self._tap = (int(pts) if t_mono is not None else -1, t_mono if t_mono is not None else now(), img)
            self.tapped += 1
            self._tap_cv.notify()
        return Gst.FlowReturn.OK

    def take_tap(self, timeout=0.5):
        """The newest tapped frame as (pts_ns, t_mono_s, BGR ndarray), or None after
        `timeout` s without one. Each frame is handed out once."""
        with self._tap_cv:
            if self._tap is None:
                self._tap_cv.wait(timeout)
            item, self._tap = self._tap, None
        return item

    def _on_sample(self, sink):
        Gst = self.Gst
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        if self.caps is None:
            self.caps = sample.get_caps()
        data = buf.extract_dup(0, buf.get_size())
        dur = buf.duration if buf.duration != Gst.CLOCK_TIME_NONE else None
        key = not buf.has_flags(Gst.BufferFlags.DELTA_UNIT)
        with self.lock:
            frame = self.encoded
            self.encoded += 1
            pts = self._pts_by_frame.pop(frame, None)      # the capture time of this frame
            if pts is None:
                return Gst.FlowReturn.OK
            item = (pts, None, dur, key, data, frame)
            self.ring.add(item)
            if self.writer is not None:
                self.writer.push(item)
        return Gst.FlowReturn.OK

    def poll_bus(self):
        """Surface pipeline errors without a GLib main loop. Returns False on a fatal error."""
        Gst = self.Gst
        while True:
            msg = self.bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.WARNING | Gst.MessageType.EOS)
            if msg is None:
                return True
            if msg.type == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                self.events.add("camera_error", f"{err.message} ({dbg})")
                return False
            if msg.type == Gst.MessageType.WARNING:
                warn, _ = msg.parse_warning()
                self.events.add("camera_warning", warn.message)
            elif msg.type == Gst.MessageType.EOS:
                self.events.add("camera_eos", "pipeline ended on its own")
                return False

    def flush(self, sync=False):
        self.csv.flush(sync)


# --------------------------------------------------------------------------------------
# The logger
# --------------------------------------------------------------------------------------
class FlightLogger:
    def __init__(self, cfg, stop, camera_test=False):
        self.cfg = cfg
        self.stop = stop
        self.camera_test = camera_test
        self.quiet = cfg["console"]["quiet"]
        oc = cfg["output"]
        self.write_csv = bool(oc["write_csv"])
        if not oc["binary"] and not self.write_csv:
            raise SystemExit("output.binary and output.write_csv are both false; nothing would be recorded")
        self.armed_only = bool(oc["armed_only"])
        self.preroll_s = float(oc["preroll_s"]) if self.armed_only else 0.0
        self.ring = PrerollRing(self.preroll_s + 1.5) if self.armed_only else None
        self.run_dir = None
        self.last_run_dir = None
        self.topic_log = None
        self.topic_stats = None
        self.events = Events(None, echo=not self.quiet)
        self.link = None
        self.camera = None
        self.camera_thread = None
        self.camera_retry_at = 0.0
        self.video = None           # this run's VideoWriter stats, after close
        self.streams = []
        self.by_name = {}
        self.identity = {}
        self.config = {}
        self.config_raw = {}
        self.t_start = None
        self.t_end = None
        self.seq = 0                # tick counter, one request per tick; continues across runs
        self.seq_at_run_start = 0
        self.idle_ticks = 0         # ticks with nothing left to ask (every stream given up on)
        self._rr = 0                # round-robin index over filler streams
        self._last_was_filler = False
        self.armed = None
        self.modes = None
        self.armed_since = None
        self.armed_intervals = []
        self.link_stalled = False
        self.last_good = None
        self.run_index = 0
        self.previous_run = None
        self.next_run = None
        self._disarmed_at = None
        self._link_base = (0, 0, 0, 0)
        self._blockers = None
        self.wall_start = None
        self.extra_meta = {}        # more top-level sections for every run's meta.yaml (manual_flight.py's `recording`)
        self.on_run_closed = None   # called as f(run_dir, report) after each run is finished (report: write_summary's dict)
        self.last_report = None

    def _open_topic_log(self):
        """The binary topic log for the current run directory (one per run)."""
        oc = self.cfg["output"]
        self.topic_stats = None
        self.topic_log = None
        if oc["binary"]:
            self.topic_log = AsyncTopicLogger(
                os.path.join(self.run_dir, oc["binary_file"]),
                queue_records=int(oc["queue_records"]),
                flush_every_s=float(oc["flush_every_s"]),
                fsync_every_s=float(oc["fsync_every_s"]))

    def connect(self):
        lc = self.cfg["link"]
        link = MSPLink(lc["port"], lc["baud"], timeout=0.3, use_v2=lc["msp_v2"])
        try:
            link.open()
        except Exception as exc:
            raise SystemExit(f"cannot open {lc['port']}: {exc}\n"
                             "Run msp/setup_jetson_uart.sh --apply once, and check nothing else "
                             "(Configurator, live-view-imu.py) is holding the port.")
        try:
            variant = link.fc_variant()
            proto, api_major, api_minor = link.api_version()
        except (MSPTimeout, MSPError) as exc:
            link.close()
            raise SystemExit(f"no MSP reply on {lc['port']} @ {lc['baud']}: {exc}\n"
                             "Check TX<->RX, GND, that the UART has MSP enabled in the Betaflight "
                             "Ports tab, and that link.baud matches the port's baud there.")
        self.identity = {"variant": variant, "msp_protocol": proto,
                         "api_version": f"{api_major}.{api_minor}"}
        for key, fn in (("fc_version", link.fc_version), ("board", link.board_id),
                        ("craft_name", link.craft_name), ("uid", link.uid)):
            try:
                self.identity[key] = fn()
            except Exception as exc:  # optional on some firmware
                self.identity[key] = None
                self.identity[f"{key}_error"] = f"{type(exc).__name__}: {exc}"
        try:
            date, clock, rev = link.build_info()
            self.identity["build"] = f"{date} {clock} git {rev}"
        except Exception:
            self.identity["build"] = None
        self.link = link
        return link

    def snapshot_config(self):
        """Read the FC settings that turn logged sticks into setpoints, once."""
        link = self.link
        raw_cmds = [
            ("status", msp.MSP_STATUS), ("rx_map", msp.MSP_RX_MAP), ("rc_tuning", msp.MSP_RC_TUNING),
            ("pid", msp.MSP_PID), ("pid_advanced", msp.MSP_PID_ADVANCED),
            ("filter_config", msp.MSP_FILTER_CONFIG), ("motor_config", msp.MSP_MOTOR_CONFIG),
            ("mixer_config", msp.MSP_MIXER_CONFIG), ("rx_config", msp.MSP_RX_CONFIG),
            ("rc_deadband", msp.MSP_RC_DEADBAND), ("feature_config", msp.MSP_FEATURE_CONFIG),
            ("sensor_alignment", msp.MSP_SENSOR_ALIGNMENT), ("acc_trim", msp.MSP_ACC_TRIM),
            ("boxids", msp.MSP_BOXIDS), ("boxnames", msp.MSP_BOXNAMES),
        ] + list(EXTRA_CONFIG_READS)
        for name, cmd in raw_cmds:
            if cmd in MSP_NEVER_SENT:      # belt and braces: this logger never writes, erases or reboots the FC
                raise SystemExit(f"snapshot_config: {name} ({cmd}) is an MSP write/action command; refused")
        payloads = {}
        for name, cmd in raw_cmds:
            try:
                payloads[name] = link.request(cmd, timeout=0.3, retries=1)
                self.config_raw[name] = payloads[name].hex()
            except (MSPTimeout, MSPError) as exc:
                payloads[name] = None
                self.config_raw[name] = f"unavailable: {type(exc).__name__}"

        box_ids = list(payloads["boxids"]) if payloads.get("boxids") else []
        names = payloads.get("boxnames")
        box_names = [n for n in names.decode("ascii", "replace").split(";") if n] if names else []
        try:
            arm_bit = box_ids.index(msp.BOX_ARM_PERMANENT_ID)
        except ValueError:
            arm_bit = 0
        self.arm_bit, self.box_names = arm_bit, box_names

        st = parse_status(payloads["status"]) if payloads.get("status") else None
        self.config = {
            "sensors": decode_sensor_flags(st["sensor_flags"]) if st else None,
            "arming_blocked_by": decode_arming_flags(st["arming_disable_flags"] or 0) if st else None,
            "loop_time_us": st["loop_time_us"] if st else None,
            "pid_profile": st["pid_profile"] if st else None,
            "rx_map": decode_rx_map(payloads["rx_map"]) if payloads.get("rx_map") else None,
            "rc_tuning": decode_rc_tuning(payloads["rc_tuning"]) if payloads.get("rc_tuning") else None,
            "motor_config": decode_motor_config(payloads["motor_config"]) if payloads.get("motor_config") else None,
            "dataflash": decode_dataflash_summary(payloads["dataflash_summary"]) if payloads.get("dataflash_summary") else None,
            "flight_mode_boxes": box_names,
            "flight_mode_box_ids": box_ids,
            "arm_bit": arm_bit,
        }

    def build_streams(self):
        """Streams for the current state: bound to the run's log and directory when a run
        is open, otherwise to the pre-roll ring only (armed-only idle)."""
        pc = self.cfg["poll"]
        tick_hz = float(pc["tick_hz"])
        rates = pc["stream_hz"]
        spec = [
            ("imu", msp.MSP_RAW_IMU, decode_imu),
            ("attitude", msp.MSP_ATTITUDE, decode_attitude),
            ("rc", msp.MSP_RC, decode_rc),
            ("motor", msp.MSP_MOTOR, decode_motor),
            ("status", msp.MSP_STATUS, make_status_decoder(self.arm_bit, self.box_names)),
            ("esc", msp.MSP_MOTOR_TELEMETRY, decode_esc),
            ("battery", msp.MSP_ANALOG, decode_battery),
            ("altitude", msp.MSP_ALTITUDE, decode_altitude),
            ("gps", msp.MSP_RAW_GPS, decode_gps),
        ]
        enabled = pc["streams"]
        in_run = self.run_dir is not None
        self.streams = [Stream(n, c, d, rates.get(n, 0), self.run_dir,
                               write_csv=self.write_csv and in_run,
                               topic_log=self.topic_log if in_run else None, ring=self.ring)
                        for n, c, d in spec if enabled.get(n, False)]
        self.by_name = {s.name: s for s in self.streams}
        if not self.streams:
            raise SystemExit("every stream is disabled in poll.streams; nothing to log")
        if self.armed_only and "status" not in self.by_name:
            raise SystemExit("--armed-only needs the status stream (poll.streams.status) to see arming")
        # Stagger the first deadlines by a tick each so streams with equal periods do not
        # all fall due together forever after.
        t0 = now()
        for i, s in enumerate(s for s in self.streams if not s.filler):
            s.next_due = t0 + i / tick_hz



    def expected_hz(self, stream):
        """The rate a stream should achieve on a healthy link: its request for a timed
        stream, an equal share of the ticks the timed streams leave free for a filler."""
        if not stream.filler:
            return stream.hz
        tick_hz = float(self.cfg["poll"]["tick_hz"])
        live = [s for s in self.streams if s.disabled is None]
        used = sum(s.hz for s in live if not s.filler)
        fillers = max(1, sum(1 for s in live if s.filler))
        return max(0.0, tick_hz - used) / fillers

    def _pick(self, t):
        """The stream that gets the tick starting at time ``t``.

        Deadlines are in seconds, not ticks, so a slow tick (a timeout holds the loop for
        reply_timeout_s) costs the filler, never the timed streams' rates. Among the due
        timed streams the one whose window closes first wins; a due stream may wait up
        to half its period, and while it can the ticks alternate between timed streams
        and the filler, so several streams falling due together cost the IMU one tick
        each, spread out, instead of a gap of several ticks.
        """
        fillers = [s for s in self.streams if s.disabled is None and s.filler]
        best = None
        for s in self.streams:
            if s.disabled is None and not s.filler and s.next_due <= t and (
                    best is None or s.deadline < best.deadline):
                best = s
        if best is not None and fillers and best.deadline > t and not self._last_was_filler:
            best = None
        if best is not None:
            best.next_due += best.period_s
            if best.next_due <= t:
                # Fell behind (oversubscribed, or the pause of a run split): resume from
                # here rather than burst to catch up and starve the filler.
                best.next_due = t + best.period_s
            self._last_was_filler = False
            return best
        if not fillers:
            self._last_was_filler = False
            return None
        self._last_was_filler = True
        self._rr += 1
        return fillers[self._rr % len(fillers)]

    def start_camera(self, attempts=1, background=True):
        """Start the continuous capture once. In the background by default, because
        Argus can take seconds and the poll loop must not wait for it."""
        cc = self.cfg["camera"]
        if not cc["enabled"]:
            if self.camera is None and self.camera_retry_at == 0.0:
                self.events.add("camera_disabled", "camera.enabled is false")
            self.camera_retry_at = float("inf")
            return
        if self.camera is not None or self.camera_thread is not None:
            return

        def go():
            for attempt in range(1, attempts + 1):
                try:
                    cam = CameraCapture(cc, self.events, self.preroll_s, test_source=self.camera_test,
                                        record_ring=self.ring)
                    cam.start()
                    self.camera = cam
                    if self.run_dir is not None:
                        # A run is already open: start its file from now.
                        cam.topic_log = self.topic_log
                        cam.attach_writer(self.run_dir, now(), write_csv=self.write_csv)
                    self.camera_thread = None
                    return
                except Exception as exc:
                    # Never let the camera take the FC log down with it. Argus can take a
                    # moment to release the sensor after a previous client.
                    self.events.add("camera_failed", f"attempt {attempt}/{attempts}: {type(exc).__name__}: {exc}")
                    if attempt < attempts:
                        time.sleep(1.0)
            self.camera_thread = None
            self.camera_retry_at = now() + 30.0
            print("WARNING: camera not recording (see the events in summary.md); retrying in 30 s",
                  file=sys.stderr, flush=True)

        if background:
            self.camera_thread = threading.Thread(target=go, name="camera-start", daemon=True)
            self.camera_thread.start()
        else:
            self.camera_thread = threading.current_thread()
            go()



    def write_meta(self):
        t_real = time.time()
        t_mono = now()
        meta = {
            "run": {
                "directory": self.run_dir,
                "started_local": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_real)),
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t_real)),
                "clock_note": "the board has no RTC: started_local/utc restart at the same fake time "
                              "every boot; the monotonic stamps are real",
                "logger_version": __version__,
                "host": socket.gethostname(),
                "platform": platform.platform(),
                "python": platform.python_version(),
                "argv": sys.argv,
                "run_index": self.run_index,
                "previous_run": self.previous_run,
                "split_on_disarm": bool(self.cfg["output"]["split_on_disarm"]),
                "armed_only": self.armed_only,
            },
            "clocks": {
                "t_mono_s_at_start": round(t_mono, 6),
                "realtime_minus_monotonic_s": round(t_real - t_mono, 6),
                "note": "t_mono_s in every CSV is CLOCK_MONOTONIC seconds; add "
                        "realtime_minus_monotonic_s for wall-clock. The Jetson has no RTC battery: "
                        "without NTP the wall clock is arbitrary, the monotonic clock is not.",
                "wall_clock_looks_unset": t_real < 1.6e9,
            },
            "flight_controller": self.identity,
            "fc_config": self.config,
            "fc_config_raw_hex": self.config_raw,
            "camera": None if self.camera is None else {
                "pipeline": self.camera.desc, "clock_domain": self.camera.clock_domain,
                "clock_delta_ms": self.camera.clock_delta_ms, "base_time_ns": self.camera.base,
                "video": "camera.mkv",
                "video_first_frame": None if self.camera.writer is None else self.camera.writer.first_frame,
                "video_t0_mono_s": None if self.camera.writer is None or self.camera.writer.t0_pts is None
                else round(self.camera.t_mono_of_pts(self.camera.writer.t0_pts), 6),
                "note": "camera_frame.frame counts from capture start; file frame = frame - "
                        "video_first_frame; file time = t_mono - video_t0_mono_s.",
            },
            "armed_only": self.armed_only,
            "preroll_s": self.preroll_s,
            "streams": {s.name: {"msp_command": s.cmd, "requested_hz": s.hz,
                                 "expected_hz": round(self.expected_hz(s), 3)}
                        for s in self.streams},
            "conventions": {
                "row_prefix": "seq = tick; one MSP request per tick, so seq is unique across the "
                              "CSVs of a run. t_mono_s = reply arrival on the Jetson; rtt_ms = time "
                              "since the request was written. Sample instant lies in "
                              "[t_mono_s - rtt_ms, t_mono_s], ~one reply's wire time before t_mono_s.",
                "scheduling": "The FC answers one MSP command per serial-task tick. Streams with "
                              "requested_hz > 0 get a tick when due; requested_hz 0 means the stream "
                              "fills every tick left over, so its rate depends on the others.",
                "imu": "raw FC counts, board frame after sensor alignment (x forward, y left, "
                       "z up). Betaflight 4.4: accel 512 counts per g; gyro raw sensor counts, "
                       "16.4 per deg/s for the 2000 deg/s range (0.061 deg/s per count; "
                       "gyroRateDps() returns counts despite its name), verified against "
                       "d(attitude)/dt on 2026-09-15.",
                "attitude": "degrees; roll/pitch resolution 0.1 deg, yaw 0..360.",
                "rc": "MSP_RC function order roll, pitch, yaw, throttle, aux1.. (already rcmap-ed), "
                      "microseconds.",
                "motor": "MSP_MOTOR 1000..2000; DShot mapped into that range by the FC.",
                "esc": "rpm mechanical, invalid_pct DShot telemetry error rate, volt V, amp A, temp C.",
                "battery": "voltage V, current A, mah_drawn mAh, rssi 0..1023.",
                "altitude": "FC estimator metres and m/s; zero without a barometer.",
                "status": "armed 0/1; cpu_load_pct and arming_disable_flags are -1 when the "
                          "firmware's reply does not carry them.",
                "camera": "frame index, capture PTS, timestamp = base_time + pts on CLOCK_MONOTONIC "
                          "(the frame boundary latched by the VI, see frame-timestamps.py), "
                          "t_handoff_s when the encoder received it.",
                "binary_log": "flight.aigplog, see topic_log.py: topics fc_<stream>, camera_frame, "
                              "event, run_metadata; every record has timestamp_ns on CLOCK_MONOTONIC "
                              "and a per-topic sequence; the trailer counts any dropped records. "
                              "export_aigplog.py writes one CSV per topic.",
            },
            "settings": self.cfg,
        }
        meta.update(self.extra_meta or {})
        with open(os.path.join(self.run_dir, "meta.yaml"), "w", encoding="utf-8") as fh:
            fh.write("# sysid_logger run metadata. Written once at start; summary.md is written at exit.\n")
            yaml.safe_dump(meta, fh, sort_keys=False, default_flow_style=False, width=100)
        if self.topic_log is not None:
            # The same metadata inside the binary log, so a copied .aigplog is self-contained.
            self.topic_log.publish("run_metadata", ["json"],
                                   [json.dumps(meta, sort_keys=True, separators=(",", ":"), default=str)])

    # -- run ---------------------------------------------------------------------------
    def _begin_run(self, note=""):
        """Per-run bookkeeping, at start and again after every split."""
        pc = self.cfg["poll"]
        self.t_start = now()
        self.t_end = None
        self.wall_start = time.time()
        self.seq_at_run_start = self.seq
        self.idle_ticks = 0
        self.armed_intervals = []
        self._blockers = None
        if self.link is not None:
            self._link_base = (self.link.crc_errors, self.link.late_replies, self.link.rx_frames, self.link.tx_frames)
        timed = [s for s in self.streams if not s.filler]
        fillers = [s for s in self.streams if s.filler]
        detail = f"tick_hz {pc['tick_hz']}; " + ", ".join(f"{s.name} {s.hz:g} Hz" for s in timed)
        if fillers:
            detail += "; " + ", ".join(f"{s.name} fills the rest (~{self.expected_hz(s):.0f} Hz)" for s in fillers)
        self.events.add("logging_started", f"{detail}; {note}" if note else detail)
        if self.cfg["blackbox"]["expected"]:
            self.events.add("blackbox_expected", "run Betaflight Blackbox alongside; pair it afterwards "
                            "with pair_blackbox.py using the arm/disarm anchors")
        used = sum(s.hz for s in timed)
        if used > float(pc["tick_hz"]):
            msg = (f"poll.stream_hz asks for {used:g} replies/s but the FC gives at most "
                   f"poll.tick_hz={pc['tick_hz']}: timed streams will run slow and the IMU gets nothing")
            self.events.add("oversubscribed", msg)
            print(f"WARNING: {msg}", file=sys.stderr, flush=True)

    def _stop_due(self, t):
        """Time to end the current run: disarmed long enough, in either automatic mode."""
        oc = self.cfg["output"]
        if self._disarmed_at is None or self.run_dir is None:
            return False
        if self.armed_only:
            return t - self._disarmed_at >= float(oc["stop_delay_s"])
        return oc["split_on_disarm"] and t - self._disarmed_at >= float(oc["split_delay_s"])



    def _rotate(self, t):
        """--split-on-disarm: finish the current run and continue in a fresh directory."""
        old = self.run_dir
        new_dir = make_run_dir(self.cfg)
        self.next_run = new_dir
        self.events.add("run_split", f"disarmed for {t - self._disarmed_at:.1f} s; "
                        f"continuing in {os.path.basename(new_dir)}", t)
        self.close_run("split", t)
        self.open_run(t, note=f"continued from {os.path.basename(old)} after disarm", run_dir=new_dir)
        self._disarmed_at = None

    def _state_file(self, text):
        try:
            d = os.path.expanduser("~/.sysid_logger")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "state"), "w") as fh:
                fh.write(text + "\n")
        except OSError:
            pass

    def open_run(self, t, note="", run_dir=None):
        """Open a run directory and bind everything to it: binary log, events, streams,
        the camera's file (with the pre-roll from the rings first), meta.yaml."""
        self.previous_run = os.path.basename(self.last_run_dir) if self.last_run_dir else None
        self.run_dir = run_dir or make_run_dir(self.cfg)
        self.last_run_dir = self.run_dir
        self.run_index += 1
        self.next_run = None
        self._open_topic_log()
        self.events = Events(self.run_dir, echo=not self.quiet, write_csv=self.write_csv, topic_log=self.topic_log)
        self.build_streams()
        preroll_note = ""
        t_from = t - self.preroll_s
        writer = None
        if self.camera is not None:
            # The file starts at the keyframe at or before the window, so the records must
            # start there too: every written frame then has its camera_frame record.
            self.camera.events = self.events
            writer = self.camera.attach_writer(self.run_dir, t_from, write_csv=self.write_csv)
            if writer.t0_pts is not None and self.camera.base:
                t_from = min(t_from, self.camera.t_mono_of_pts(writer.t0_pts))
        if self.ring is not None and self.topic_log is not None:
            n, span = self.ring.drain(self.topic_log, round(t_from * 1e9))
            preroll_note = f"{n} records, {span:.1f} s"
        if self.camera is not None:
            self.camera.topic_log = self.topic_log
            if writer is not None and writer.preroll_frames:
                preroll_note += f"{'; ' if preroll_note else ''}{writer.preroll_frames} video frames"
        self.video = None
        self.write_meta()
        self._begin_run(note=note)
        if preroll_note:
            self.events.add("preroll", preroll_note)
        self._state_file(f"run {self.run_dir}")
        if not self.quiet:
            print(f"sysid_logger: run {self.run_dir}", flush=True)

    def close_run(self, reason, t=None):
        """Finish the open run (camera EOS, trailer, summary) and go back to idle sinks."""
        if self.run_dir is None:
            return
        self.t_end = now() if t is None else t
        self._finish_run()
        self.run_dir = None
        self.topic_log = None
        self.events = Events(None, echo=not self.quiet)
        if self.camera is not None:
            self.camera.events = self.events
            self.camera.topic_log = None
        self.build_streams()
        self._state_file("idle")
        if not self.quiet:
            print(f"sysid_logger: run finished ({reason}): {self.last_run_dir}/summary.md", flush=True)
        if self.on_run_closed is not None:
            try:
                self.on_run_closed(self.last_run_dir, self.last_report)
            except Exception as exc:   # a report must never take the logger down
                print(f"WARNING: after the run: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)



    def run(self, duration=None):
        """Open a run now and serve until stopped (the non-armed-only modes)."""
        self.open_run(now())
        self.serve(duration)

    def serve(self, duration=None):
        """The poll loop, in any state. Armed-only: waits for the FC to arm, records, and
        closes the run after the FC has been disarmed for output.stop_delay_s."""
        pc = self.cfg["poll"]
        oc = self.cfg["output"]
        lc = self.cfg["link"]
        period = 1.0 / float(pc["tick_hz"])
        reply_timeout = float(lc["reply_timeout_s"])
        status_every = float(self.cfg["console"]["status_line_every_s"])

        t0 = now()
        if self.last_good is None:
            self.last_good = t0
        next_send = t0
        next_status = t0 + status_every
        next_flush = t0 + float(oc["flush_every_s"])
        next_fsync = t0 + float(oc["fsync_every_s"])
        next_idle_note = t0 + 30.0
        deadline = None if duration is None else t0 + duration
        ticks_at_status = self.seq
        if self.armed_only and self.run_dir is None and not self.quiet:
            print(f"armed-only: waiting for the FC to arm (pre-roll {self.preroll_s:g} s)", flush=True)
            self._state_file("idle")

        try:
            while not self.stop.is_set():
                # One request per tick. The next tick starts once the reply is back (the FC
                # answers one command per serial-task tick, so the FC paces the loop and
                # never has a second request queued behind the first) and never sooner
                # than 1/tick_hz after the last request was written.
                t = now()
                if t < next_send:
                    if self.stop.wait(next_send - t):
                        break
                    t = now()
                if self.link is None:
                    if not self._reconnect():
                        if self.stop.wait(float(lc["reconnect_every_s"])):
                            break
                        continue
                self.seq += 1
                stream = self._pick(t)
                if stream is None:
                    self.idle_ticks += 1
                    next_send = t + period
                else:
                    next_send = self._request(stream, self.seq, reply_timeout) + period

                t = now()
                if self._stop_due(t):
                    if self.armed_only:
                        self.events.add("run_end", f"disarmed for {t - self._disarmed_at:.1f} s", t)
                        self.close_run("disarmed", t)
                        self._disarmed_at = None
                    else:
                        self._rotate(t)
                    ticks_at_status = self.seq
                    t = now()
                    next_send = t
                elif (self.run_dir is not None and self.armed_only
                      and t - self.last_good > float(lc["stall_stop_s"])):
                    self.events.add("run_end", f"no reply from the FC for {t - self.last_good:.1f} s", t)
                    self.close_run("link lost", t)
                    self.armed = None
                    self._disarmed_at = None
                    self.armed_since = None
                if t >= next_flush:
                    self._flush(sync=t >= next_fsync)
                    next_flush = t + float(oc["flush_every_s"])
                    if t >= next_fsync:
                        next_fsync = t + float(oc["fsync_every_s"])
                if t >= next_status:
                    if self.run_dir is not None:
                        self._tick(t, self.seq - ticks_at_status, t - (next_status - status_every))
                    elif t >= next_idle_note and not self.quiet and self.cfg["console"]["status_line"]:
                        imu = self.by_name.get("imu")
                        print(f"idle: waiting for arm | {(self.seq - ticks_at_status) / status_every:.0f} tick/s"
                              + (f" | imu {(imu.csv.rows - imu.rows_at_tick) / status_every:.0f} Hz" if imu else "")
                              + f" | {'ARMED' if self.armed else 'DISARMED' if self.armed is not None else 'arm ?'}"
                              + (f" | cam {self.camera.frames} frames" if self.camera else " | no camera"), flush=True)
                        next_idle_note = t + 30.0
                    for s in self.streams:
                        s.rows_at_tick = s.csv.rows
                    ticks_at_status = self.seq
                    next_status = t + status_every
                    self._camera_housekeeping(t)
                if deadline is not None and t >= deadline:
                    if self.run_dir is not None:
                        self.events.add("logging_stopped", f"--duration {duration} s reached")
                    break
            if self.stop.is_set() and self.run_dir is not None:
                # Ctrl-C / SIGTERM, whether the loop saw it at its top or inside a wait (a `while .. else`
                # missed the second, and the run's last event was then whatever came before)
                self.events.add("logging_stopped", "signal")
        finally:
            self.t_end = now()
            self.close()

    def _camera_housekeeping(self, t):
        """Once a status period: surface camera errors, restart a dead capture."""
        if self.camera is not None:
            if not self.camera.poll_bus():
                try:
                    self.camera.stop()
                except Exception as exc:
                    self.events.add("camera_error", f"on stop: {type(exc).__name__}: {exc}")
                self.camera = None
                self.camera_retry_at = t + 30.0
        elif self.camera_thread is None and t >= self.camera_retry_at and self.cfg["camera"]["enabled"]:
            self.start_camera(attempts=1)

    def _reconnect(self):
        """After a serial error: try to reopen the link. Returns True when it answers."""
        try:
            self.connect()
            self.events.add("link_reopened", self.cfg["link"]["port"])
            self.last_good = now()
            self.link_stalled = False
            return True
        except SystemExit as exc:
            if not getattr(self, "_reconnect_noted", False):
                self._reconnect_noted = True
                print(f"link down, retrying every {self.cfg['link']['reconnect_every_s']:g} s: {exc}",
                      file=sys.stderr, flush=True)
            return False



    def _request(self, stream, seq, timeout):
        """Send one request, wait for its reply (or the timeout) and record it.
        Returns the time the request was written."""
        try:
            t_sent, replies = self.link.request_batch([stream.cmd], timeout=timeout)
        except (serial.SerialException, OSError) as exc:
            # The port itself failed (USB adapter unplugged, driver reset): drop the link
            # and let serve() reopen it. On the Jetson UART an unpowered FC does not raise;
            # its replies simply stop, which the stall logic handles.
            self.events.add("link_error", f"{type(exc).__name__}: {exc}")
            try:
                self.link.close()
            except Exception:
                pass
            self.link = None
            self._reconnect_noted = False
            return now()
        t = now()
        others_answering = (t - self.last_good) < 0.5
        values = stream.handle(replies.get(stream.cmd), t_sent, seq, self.events, others_answering)
        if values is not None:
            self.last_good = t
            if stream.name == "status":
                self._track_status(values, t_sent)
            if self.link_stalled:
                self.link_stalled = False
                self.events.add("link_ok", "FC answering again")
        elif t - self.last_good > 1.0 and not self.link_stalled:
            self.link_stalled = True
            self.events.add("link_stalled", f"no reply for {t - self.last_good:.1f} s "
                            f"(crc_errors={self.link.crc_errors})")
        return t_sent



    def _track_status(self, st, t):
        armed = bool(st["armed"])
        if armed != self.armed:
            if armed and self.armed_only and self.run_dir is None:
                # Open the run first so the armed event lands in it; the event is stamped
                # after the run's own start event so the event topic stays in order.
                self.open_run(t, note=f"armed-only run {self.run_index + 1}")
                t = now()
            if self.armed is not None or armed:
                self.events.add("armed" if armed else "disarmed", f"modes={st['modes'] or '-'}", t)
            if armed:
                self.armed_since = t
                self._disarmed_at = None
            else:
                if self.armed_since is not None:
                    self.armed_intervals.append((self.armed_since, t))
                    self.armed_since = None
                # Only a real arm -> disarm transition schedules a stop; a run that never
                # armed (bench, or the run opened by a split) stays open.
                if self.armed:
                    self._disarmed_at = t
            self.armed = armed
        modes = st["modes"]
        if modes != self.modes:
            if self.modes is not None:
                self.events.add("modes", modes or "-", t)
            self.modes = modes
        if st["arming_disable_reasons"] and not armed and st["arming_disable_reasons"] != self._blockers:
            self._blockers = st["arming_disable_reasons"]
            self.events.add("arming_blocked_by", self._blockers, t)



    def _flush(self, sync):
        # The binary log's writer thread flushes itself on output.flush/fsync_every_s.
        if not self.write_csv or self.run_dir is None:
            return
        for s in self.streams:
            s.csv.flush(sync)
        self.events.csv.flush(sync)
        if self.camera is not None:
            self.camera.flush(sync)



    def _tick(self, t, ticks, dt):
        if self.quiet or not self.cfg["console"]["status_line"]:
            return
        dt = max(dt, 1e-3)
        rates = []
        for s in self.streams:
            if s.disabled is None and (s.filler or s.hz >= 2):
                rates.append(f"{s.name} {(s.csv.rows - s.rows_at_tick) / dt:.1f}")
            s.rows_at_tick = s.csv.rows
        armed = "ARMED" if self.armed else ("DISARMED" if self.armed is not None else "arm ?")
        batt = self.by_name.get("battery")
        bl = batt.last if batt and batt.last else None
        rc = self.by_name.get("rc")
        rl = rc.last if rc and rc.last else None
        parts = [
            f"{t - self.t_start:7.1f} s",
            f"{ticks / dt:5.1f} tick/s",
            " ".join(rates) + " Hz",
            f"{armed} {self.modes or '-'}",
            f"{bl['voltage_v']:.2f} V {bl['current_a']:.1f} A" if bl else "batt -",
            (f"sticks R{rl['roll_us']} P{rl['pitch_us']} Y{rl['yaw_us']} T{rl['throttle_us']}" if rl else "sticks -"),
            f"to {sum(s.timeouts for s in self.streams)} rej {sum(s.rejects for s in self.streams)} "
            f"crc {self.link.crc_errors} late {self.link.late_replies}",
        ]
        if self.camera is not None:
            cf = self.camera.frames
            parts.append(f"cam {(cf - self.camera.frames_at_tick) / dt:.1f} fps")
            self.camera.frames_at_tick = cf
        if self.topic_log is not None and self.run_dir is not None:
            st = self.topic_log.stats()
            dropped = sum(st["dropped_records"].values())
            if dropped or st["writer_error"]:
                parts.append(f"LOG drop {dropped}" + (f" err {st['writer_error']}" if st["writer_error"] else ""))
        print(" | ".join(parts), flush=True)

    # -- teardown ----------------------------------------------------------------------
    def _close_camera(self):
        """End this run's video file; the capture itself keeps running."""
        if self.camera is not None:
            try:
                writer = self.camera.detach_writer()
            except Exception as exc:
                self.events.add("camera_error", f"on close: {type(exc).__name__}: {exc}")
                writer = None
            if writer is not None:
                self.video = writer
                self.events.add("video_closed", f"{writer.frames} frames ({writer.preroll_frames} pre-roll), "
                                f"{writer.errors} not written")



    def _finish_run(self):
        """Close everything that belongs to the current run directory. The link stays open."""
        self._close_camera()
        if self.armed_since is not None:
            self.armed_intervals.append((self.armed_since, self.t_end))
            self.armed_since = None
        for s in self.streams:
            s.csv.close()
        self.events.csv.close()
        if self.topic_log is not None:
            # Drains the queue and writes the trailer. Blocking here is fine: the run is
            # over, or (on a split) the aircraft is disarmed on the ground.
            self.topic_stats = self.topic_log.close()
            if self.topic_stats.get("writer_error"):
                print(f"WARNING: binary log writer: {self.topic_stats['writer_error']}",
                      file=sys.stderr, flush=True)
        self.write_blackbox_pairing_note()
        self.write_summary()

    def write_blackbox_pairing_note(self):
        """Concrete anchors for aligning a Betaflight Blackbox log to this run's clock."""
        arms = [t for t, event, _ in self.events.items if event == "armed"]
        disarms = [t for t, event, _ in self.events.items if event == "disarmed"]
        lines = [
            "# Betaflight Blackbox pairing", "",
            "The FC Blackbox is the PID-rate record of gyro, setpoint and motor output. "
            "flight.aigplog is the Jetson-clock record of FC replies, camera frames and events.",
            "", "## Jetson anchors (t_mono_s)", "",
        ]
        if arms and disarms:
            lines += [f"- first armed: `{arms[0]:.6f}`",
                      f"- first disarmed after arming: `{disarms[0]:.6f}`", "",
                      "Read the matching arm and disarm timestamps (microseconds) in Blackbox "
                      "Explorer, then:", "", "```sh",
                      f"./pair_blackbox.py {os.path.basename(self.run_dir)} --bbl <flight.bbl> \\",
                      "  --blackbox-arm-us <value> --blackbox-disarm-us <value>", "```",
                      "", "That writes blackbox_alignment.json with the two-anchor clock mapping."]
        else:
            lines.append("- no complete arm/disarm pair in this run; no two-anchor mapping can be fitted.")
        with open(os.path.join(self.run_dir, "blackbox_pairing.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

    def close(self):
        if self.run_dir is not None:
            self.close_run("stopped")
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
            self.camera = None
        if self.link is not None:
            self.link.close()



    def write_summary(self):
        dur = max(1e-6, (self.t_end or now()) - (self.t_start or now()))
        armed_total = sum(b - a for a, b in self.armed_intervals)
        fc = self.identity
        ticks = self.seq - self.seq_at_run_start
        if self.link is not None:
            crc, late, rx, tx = (v - b for v, b in zip(
                (self.link.crc_errors, self.link.late_replies, self.link.rx_frames, self.link.tx_frames),
                self._link_base))
        else:
            crc = late = rx = tx = "?"
        lines = [
            f"# Flight log {os.path.basename(self.run_dir)}", "",
            f"- Started: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(getattr(self, 'wall_start', time.time())))} "
            f"local, t_mono_s {self.t_start:.3f}",
            f"- Duration: {dur:.1f} s",
        ]
        if self.run_index > 1 or getattr(self, "next_run", None):
            chain = [f"run {self.run_index} of this logger session"]
            if self.previous_run:
                chain.append(f"previous: {self.previous_run}")
            if getattr(self, "next_run", None):
                chain.append(f"next: {os.path.basename(self.next_run)}")
            lines.append("- " + ", ".join(chain))
        lines += [
            f"- Flight controller: {fc.get('variant')} {fc.get('fc_version')} on {fc.get('board')}, "
            f"uid {fc.get('uid')}, craft '{fc.get('craft_name') or ''}'",
            f"- Link: {self.cfg['link']['port']} @ {self.cfg['link']['baud']}, one MSP request per tick, "
            f"{ticks / dur:.1f} ticks/s achieved (poll.tick_hz {self.cfg['poll']['tick_hz']})",
            f"- Armed: {len(self.armed_intervals)} interval(s), {armed_total:.1f} s in total",
            "",
            "## Streams", "",
            "| stream | rows | achieved Hz | requested Hz | expected Hz | timeouts | rejected | malformed | note |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for s in self.streams:
            requested = "fill" if s.filler else f"{s.hz:g}"
            lines.append(f"| {s.name} | {s.csv.rows} | {s.csv.rows / dur:.1f} | {requested} | "
                         f"{self.expected_hz(s):.1f} | {s.timeouts} | {s.rejects} | {s.malformed} | "
                         f"{s.disabled or ''} |")
        lines += ["", "## Binary log", ""]
        if self.topic_stats is not None:
            st = self.topic_stats
            dropped = sum(st["dropped_records"].values())
            lines += [
                f"- {os.path.basename(st['path'])}: {st['written_records']} records written, "
                f"{st['accepted_records']} accepted, {dropped} dropped",
                f"- queue high-water {st['queue_high_water_records']} / {st['queue_capacity_records']} records",
                f"- writer errors: {st['write_errors']}" + (f" ({st['writer_error']})" if st["writer_error"] else ""),
                "- topics: " + ", ".join(f"{name} ({len(spec['fields'])} fields)" for name, spec in st["topics"].items()),
            ]
            if st["dropped_records"]:
                lines.append("- dropped per topic: " + ", ".join(f"{k}={v}" for k, v in st["dropped_records"].items()))
            lines.append("")
            lines.append("A dropped record is one the bounded queue could not take because the writer fell "
                         "behind; its sequence number is missing from the topic. export_aigplog.py "
                         "writes one CSV per topic.")
        else:
            lines.append("- disabled (output.binary is false); CSV files only")
        if self.armed_only:
            lines.append(f"- Armed-only run {self.run_index}: pre-roll {self.preroll_s:g} s before the arm, "
                         f"closed {float(self.cfg['output']['stop_delay_s']):g} s after the disarm")
        lines += [
            "", "## Link", "",
            "| ticks | ticks/s | idle ticks | crc errors | late replies | frames rx | frames tx |",
            "|---|---|---|---|---|---|---|",
            f"| {ticks} | {ticks / dur:.1f} | {self.idle_ticks} | {crc} | {late} | {rx} | {tx} |",
            "",
            "One MSP request per tick; the FC answers one command per serial-task tick (100 Hz on "
            "Betaflight), so ticks/s near 100 means the link was fully used. 'fill' streams take "
            "every tick the timed streams leave free, so their expected rate depends on the others. "
            "A timeout is a request the FC did not answer within reply_timeout_s; the row is simply "
            "missing and the stream is asked again when next due. Idle ticks had nothing left to "
            "ask. CRC errors mean line corruption. Late replies are stragglers from an earlier tick, "
            "dropped in favour of the fresh reply.",
            "",
            "## Camera", "",
        ]
        if self.video is not None:
            v = self.video
            t0 = self.camera.t_mono_of_pts(v.t0_pts) if (self.camera is not None and v.t0_pts is not None) else None
            lines += [f"- camera.mkv: {v.frames} frames written ({v.preroll_frames} pre-roll, {v.errors} not written), "
                      f"{v.size_bytes() / 1e6:.1f} MB, {(v.frames - v.preroll_frames) / dur:.2f} fps during the run",
                      f"- first frame in the file: camera_frame #{v.first_frame}"
                      + (f" at t_mono_s {t0:.3f}" if t0 is not None else ""),
                      f"- capture: {self.camera.frames if self.camera else '?'} frames since start, "
                      f"{self.camera.no_pts if self.camera else '?'} without a timestamp, "
                      f"pipeline clock {self.camera.clock_domain if self.camera else '?'}"]
        else:
            lines.append("- not recorded (see events)")
        lines += ["", "## Armed intervals", ""]
        if self.armed_intervals:
            lines += ["| from t_mono_s | to t_mono_s | seconds |", "|---|---|---|"]
            lines += [f"| {a:.3f} | {b:.3f} | {b - a:.1f} |" for a, b in self.armed_intervals]
        else:
            lines.append("- never armed")
        lines += ["", "## Events", "", "| t_mono_s | event | detail |", "|---|---|---|"]
        lines += [f"| {t:.3f} | {e} | {d} |" for t, e, d in self.events.items]
        lines += ["", "## Files", ""]
        for name in sorted(os.listdir(self.run_dir)):
            path = os.path.join(self.run_dir, name)
            lines.append(f"- {name} ({os.path.getsize(path) / 1e6:.2f} MB)")
        with open(os.path.join(self.run_dir, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        st = self.topic_stats or {}
        v = self.video
        self.last_report = {
            "run_dir": self.run_dir, "duration_s": dur, "armed_s": armed_total, "ticks_per_s": ticks / dur,
            "streams": {s.name: {"rows": s.csv.rows, "hz": s.csv.rows / dur, "expected_hz": self.expected_hz(s),
                                 "timeouts": s.timeouts, "rejected": s.rejects, "malformed": s.malformed,
                                 "disabled": s.disabled} for s in self.streams},
            "video": None if v is None else {"frames": v.frames, "preroll_frames": v.preroll_frames,
                                             "not_written": v.errors, "mb": v.size_bytes() / 1e6},
            "dropped_records": sum((st.get("dropped_records") or {}).values()),
            "written_records": st.get("written_records"), "writer_error": st.get("writer_error"),
        }


# --------------------------------------------------------------------------------------
# Settings, run directory, entry point
# --------------------------------------------------------------------------------------
def set_prop(props, key, value):
    """`props` (an nvarguscamerasrc property string) with `key` set to `value`, replaced in
    place or appended; same rule camera_profile_test.py's sweep uses so a run's argus_props
    reads the same way whichever tool set it."""
    pat = re.compile(r"%s\s*=\s*(?:'[^']*'|\"[^\"]*\"|\S+)" % re.escape(key))
    new = "%s='%s'" % (key, value)
    return pat.sub(lambda _m: new, props, count=1) if pat.search(props) else (props + " " + new).strip()


def merge(defaults, override):
    out = {}
    for k, v in defaults.items():
        o = override.get(k) if isinstance(override, dict) else None
        out[k] = merge(v, o if isinstance(o, dict) else {}) if isinstance(v, dict) else (v if o is None else o)
    if isinstance(override, dict):
        for k, v in override.items():
            if k not in out:
                out[k] = v
    return out


def load_settings(path, args):
    loaded = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            loaded = yaml.safe_load(fh) or {}
    elif path and path != DEFAULT_CONFIG:
        raise SystemExit(f"settings file not found: {path}")
    cfg = merge(DEFAULTS, loaded)
    legacy = [k for k in ("hz", "status_hz", "slow_hz") if k in (loaded.get("poll") or {})]
    if legacy:
        for k in legacy:
            cfg["poll"].pop(k, None)
        print(f"WARNING: poll.{' / poll.'.join(legacy)} in {path} belong to the old burst-polling "
              "logger and are ignored; rates are now poll.tick_hz and poll.stream_hz (see "
              "sysid_logger.yaml)", file=sys.stderr, flush=True)
    if args.port:
        cfg["link"]["port"] = args.port
    if args.baud:
        cfg["link"]["baud"] = args.baud
    if args.out:
        cfg["output"]["dir"] = args.out
    if args.name:
        cfg["output"]["name"] = args.name
    if args.tick_hz:
        cfg["poll"]["tick_hz"] = args.tick_hz
    for item in args.hz or []:
        name, _, value = item.partition("=")
        names = ", ".join(cfg["poll"]["stream_hz"])
        try:
            hz = float(value)
        except ValueError:
            hz = None
        if name not in cfg["poll"]["stream_hz"] or hz is None or hz < 0:
            raise SystemExit(f"--hz expects STREAM=HZ (0 = fill every free tick) with STREAM one of "
                             f"{names}; got '{item}'")
        cfg["poll"]["stream_hz"][name] = hz
        cfg["poll"]["streams"][name] = True   # asking for a rate means you want the stream on
    if args.gps:
        cfg["poll"]["streams"]["gps"] = True
    if args.no_camera:
        cfg["camera"]["enabled"] = False
    if args.exposure_ms is not None:
        ns = int(round(args.exposure_ms * 1e6))
        cfg["camera"]["argus_props"] = set_prop(cfg["camera"]["argus_props"] or "",
                                                 "exposuretimerange", "%d %d" % (ns, ns))
    if args.csv:
        cfg["output"]["write_csv"] = True
    if args.split_on_disarm:
        cfg["output"]["split_on_disarm"] = True
    if args.armed_only:
        cfg["output"]["armed_only"] = True
    if args.preroll_s is not None:
        cfg["output"]["preroll_s"] = max(0.0, args.preroll_s)
    if args.no_status_line:
        cfg["console"]["status_line"] = False
    if args.quiet:
        cfg["console"]["quiet"] = True
    return cfg


def make_run_dir(cfg):
    """<NNNN>[_name]: no timestamp (the board has no RTC, so the wall clock restarts on
    every boot); NNNN never restarts, see run_dirs.py."""
    return run_dirs.make_run_dir(cfg["output"]["dir"], cfg["output"]["name"] or "")





def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help=f"settings YAML (default {DEFAULT_CONFIG})")
    ap.add_argument("--port", help="override link.port")
    ap.add_argument("--baud", type=int, help="override link.baud")
    ap.add_argument("--out", help="override output.dir")
    ap.add_argument("--name", help="run directory suffix, e.g. hover1 (output.name)")
    ap.add_argument("--hz", action="append", metavar="STREAM=HZ",
                    help="override one poll.stream_hz entry, e.g. --hz motor=25 --hz rc=5; "
                         "0 means fill every tick the others leave free (repeatable)")
    ap.add_argument("--tick-hz", type=float, help="override poll.tick_hz (the FC's MSP serial task rate)")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    ap.add_argument("--gps", action="store_true", help="also poll MSP_RAW_GPS")
    ap.add_argument("--no-camera", action="store_true", help="FC telemetry only")
    ap.add_argument("--exposure-ms", type=float,
                    help="pin camera.argus_props' exposuretimerange to this many milliseconds "
                         "(equal min/max, as show-camera.py/camera_profile_test.py do); the rest "
                         "of argus_props (gain range, anti-banding, ...) is unchanged, e.g. the "
                         "3 ms profile from run 0070 is --exposure-ms 3")
    ap.add_argument("--csv", action="store_true",
                    help="also write the per-stream CSVs during the run (output.write_csv); "
                         "normally run export_aigplog.py on flight.aigplog afterwards instead")
    ap.add_argument("--camera-test", action="store_true",
                    help="record videotestsrc instead of the camera (checks the recorder without hardware)")
    ap.add_argument("--split-on-disarm", action="store_true",
                    help="after the FC has been disarmed for output.split_delay_s, finish this run "
                         "(camera EOS, summary.md) and continue in a new run directory, so each "
                         "flight is a complete run even if the battery is pulled later")
    ap.add_argument("--armed-only", action="store_true",
                    help="service mode: no run while the FC is disarmed; on arm open a run and write the "
                         "last output.preroll_s of IMU, status and video first; close the run "
                         "output.stop_delay_s after the disarm, then wait for the next arm")
    ap.add_argument("--preroll-s", type=float, help="override output.preroll_s for --armed-only")
    ap.add_argument("--no-status-line", action="store_true",
                    help="no once-a-second status line (events are still echoed); for running as a service")
    ap.add_argument("--quiet", action="store_true", help="no status line, no event echo")
    return ap.parse_args(argv)


def main(argv=None, stop=None):
    args = parse_args(argv)
    cfg = load_settings(args.config, args)
    stop = threading.Event() if stop is None else stop

    def on_signal(signum, _frame):
        stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, on_signal)
        except ValueError:      # not the main thread (tests)
            pass

    base = os.path.expanduser(cfg["output"]["dir"])
    os.makedirs(base, exist_ok=True)
    free_gb = shutil.disk_usage(base).free / 1e9
    if not cfg["console"]["quiet"]:
        print(f"sysid_logger {__version__}: runs go to {base} ({free_gb:.1f} GB free)", flush=True)
    if free_gb < 1.0:
        print("WARNING: under 1 GB free; video needs ~1 GB per 15 min at 8 Mbit/s", file=sys.stderr)
    if time.time() < 1.6e9:
        print("WARNING: the wall clock looks unset (no RTC/NTP); the stamp in the run directory name and "
              "started_local in meta.yaml are arbitrary, t_mono_s is still fine", file=sys.stderr)

    logger = FlightLogger(cfg, stop, camera_test=args.camera_test)
    logger.connect()
    if not cfg["console"]["quiet"]:
        fc = logger.identity
        print(f"FC: {fc['variant']} {fc.get('fc_version')} on {fc.get('board')} "
              f"(MSP API {fc['api_version']}), uid {fc.get('uid')}", flush=True)
    logger.snapshot_config()
    if not cfg["console"]["quiet"]:
        blockers = logger.config.get("arming_blocked_by") or []
        print(f"sensors: {', '.join(logger.config.get('sensors') or []) or 'none'}; "
              f"arming blocked by: {', '.join(blockers) or 'nothing'}; "
              f"rcmap {(logger.config.get('rx_map') or {}).get('rcmap', '?')}", flush=True)
    if cfg["output"]["armed_only"]:
        logger.build_streams()
        logger.start_camera(attempts=3)
        logger.serve(duration=args.duration)
    else:
        logger.start_camera(attempts=1, background=False)
        if not cfg["console"]["quiet"]:
            print("logging. Ctrl-C to stop.", flush=True)
        logger.run(duration=args.duration)
    if not cfg["console"]["quiet"] and logger.last_run_dir:
        print(f"done: {logger.last_run_dir}/summary.md", flush=True)
    return 0



if __name__ == "__main__":
    sys.exit(main())
