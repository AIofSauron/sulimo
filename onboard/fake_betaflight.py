#!/usr/bin/env python3
"""A simulated Betaflight FC behind a stand-in for pyserial's Serial, for the recorder tests (test_sysid_logger.py,
test_manual_flight.py). No hardware, no pty, any OS.

Like Betaflight it answers ONE MSP command per 10 ms serial tick, however many are queued. It answers the commands
the recorder reads, rejects MSP_MOTOR_TELEMETRY unless ``FakeFC.esc_telemetry`` (firmware without DShot telemetry),
never answers MSP_RAW_GPS (a timeout), and arms itself in ``FakeFC.ARM_WINDOWS``. ``FakeFC.silent`` stops every reply
(power pulled). A port named in ``FakeSerial.locked`` refuses to open, as pyserial's exclusive lock does when another
process holds it. ``FakeFC.log`` collects every command any fake FC was asked, for the read-only checks.

    import fake_betaflight as fb
    msp.serial.Serial = fb.FakeSerial
"""
import math
import struct
import threading
import time

import msp
import serial

def frame(cmd, payload=b"", ok=True):
    body = bytes((len(payload), cmd)) + payload
    crc = 0
    for b in body:
        crc ^= b
    return (b"$M>" if ok else b"$M!") + body + bytes((crc,))


def parse_requests(buf):
    out = []
    while True:
        i = buf.find(b"$")
        if i < 0:
            del buf[:]
            break
        if i:
            del buf[:i]
        if len(buf) < 5:
            break
        if buf[1] != 0x4D or buf[2] != 0x3C:
            del buf[:1]
            continue
        size, cmd = buf[3], buf[4]
        total = 6 + size
        if len(buf) < total:
            break
        out.append((cmd, bytes(buf[5:5 + size])))
        del buf[:total]
    return out


class FakeFC:
    BOX_IDS = [0, 1, 2, 13]                    # ARM, ANGLE, HORIZON, BEEPER
    BOX_NAMES = b"ARM;ANGLE;HORIZON;BEEPER;"
    TICK_S = 0.010                             # Betaflight's serial task: one MSP command per tick

    def __init__(self):
        self.t0 = time.monotonic()
        self.requests = {}
        self.last_tick = self.t0               # when the last command was served

    def serve_at(self, t_now):
        """The tick at which the next queued command is answered: the next 10 ms boundary
        after now, and never the same tick as the previous command."""
        k = math.floor((t_now - self.t0) / self.TICK_S) + 1
        due = self.t0 + k * self.TICK_S
        if due <= self.last_tick:
            due = self.last_tick + self.TICK_S
        self.last_tick = due
        return due

    ARM_WINDOWS = [(0.4, 0.9)]                 # seconds after the link opened; tests may override
    silent = False                             # True: the FC stops answering (power pulled)
    esc_telemetry = False                      # True: MSP_MOTOR_TELEMETRY answered (bidirectional DShot on)
    log = []                                   # every command asked of any fake FC, in order

    def armed(self):
        t = time.monotonic() - self.t0
        return any(a < t < b for a, b in self.ARM_WINDOWS)

    def reply(self, cmd):
        self.requests[cmd] = self.requests.get(cmd, 0) + 1
        FakeFC.log.append(cmd)
        t = time.monotonic() - self.t0
        if cmd == msp.MSP_API_VERSION:
            return frame(cmd, bytes([0, 1, 45]))
        if cmd == msp.MSP_FC_VARIANT:
            return frame(cmd, b"BTFL")
        if cmd == msp.MSP_FC_VERSION:
            return frame(cmd, bytes([4, 4, 3]))
        if cmd == msp.MSP_BOARD_INFO:
            return frame(cmd, b"SH74" + bytes(10))
        if cmd == msp.MSP_BUILD_INFO:
            return frame(cmd, b"Sep 15 2026" + b"12:00:00" + b"abc1234")
        if cmd == msp.MSP_NAME:
            return frame(cmd, b"PQ1")
        if cmd == msp.MSP_UID:
            return frame(cmd, struct.pack("<3I", 0xdeadbeef, 0x01234567, 0x89abcdef))
        if cmd == msp.MSP_BOXIDS:
            return frame(cmd, bytes(self.BOX_IDS))
        if cmd == msp.MSP_BOXNAMES:
            return frame(cmd, self.BOX_NAMES)
        if cmd == msp.MSP_RX_MAP:
            return frame(cmd, bytes([0, 1, 3, 2, 4, 5, 6, 7]))       # AETR1234
        if cmd == msp.MSP_RC_TUNING:
            return frame(cmd, bytes([100, 0, 70, 70, 70, 0, 50, 0]) + struct.pack("<H", 1650)
                         + bytes([0, 100, 100, 0, 0, 100]) + struct.pack("<HHH", 1998, 1998, 1998)
                         + bytes([3]))
        if cmd == msp.MSP_MOTOR_CONFIG:
            return frame(cmd, struct.pack("<HHH", 1070, 2000, 1000) + bytes([4, 14, 1, 0]))
        if cmd in (msp.MSP_PID, msp.MSP_PID_ADVANCED, msp.MSP_FILTER_CONFIG, msp.MSP_MIXER_CONFIG,
                   msp.MSP_RX_CONFIG, msp.MSP_RC_DEADBAND, msp.MSP_FEATURE_CONFIG,
                   msp.MSP_SENSOR_ALIGNMENT, msp.MSP_ACC_TRIM):
            return frame(cmd, bytes(range(12)))
        if cmd == msp.MSP_RAW_IMU:
            acc = (int(40 * math.sin(3 * t)), int(-30 * math.cos(2 * t)), 512)
            gyro = (int(200 * math.sin(5 * t)), int(150 * math.cos(4 * t)), 7)
            return frame(cmd, struct.pack("<9h", *acc, *gyro, 0, 0, 0))
        if cmd == msp.MSP_ATTITUDE:
            return frame(cmd, struct.pack("<3h", int(200 * math.sin(t)), int(-100 * math.cos(t)), 271))
        if cmd == msp.MSP_RC:
            return frame(cmd, struct.pack("<8H", 1500, 1510, 1490, 1000 + int(300 * (t % 1)), 1800, 1000, 1000, 1000))
        if cmd == msp.MSP_MOTOR:
            return frame(cmd, struct.pack("<8H", 1200, 1210, 1190, 1205, 0, 0, 0, 0))
        if cmd == msp.MSP_STATUS:
            flags = (1 if self.armed() else 0) | (1 << 1)             # ARM bit 0, ANGLE bit 1
            blockers = 0 if self.armed() else (1 << 25)               # ARM_SWITCH
            return frame(cmd, struct.pack("<HHHIB", 250, 0, 0b100011, flags, 0)
                         + struct.pack("<H", 21) + struct.pack("<H", 125)
                         + bytes([0]) + bytes([26]) + struct.pack("<I", blockers) + bytes([0]))
        if cmd == msp.MSP_ANALOG:
            return frame(cmd, struct.pack("<BHHhH", 165, 350, 99, 512, 1652))
        if cmd == msp.MSP_ALTITUDE:
            return frame(cmd, struct.pack("<ih", 123, -5))
        if cmd == msp.MSP_MOTOR_TELEMETRY:
            if self.esc_telemetry:
                rpm = 20000 + int(5000 * math.sin(2 * t))
                return frame(cmd, bytes([4]) + b"".join(struct.pack("<IHBHHH", rpm + 10 * m, 12, 0, 0, 0, 0) for m in range(4)))
            return frame(cmd, b"", ok=False)                          # firmware without it
        if cmd == 70:                                                 # MSP_DATAFLASH_SUMMARY: 16 MB, 1 MB used
            return frame(cmd, struct.pack("<BIII", 3, 256, 16 * 1024 * 1024, 1024 * 1024))
        if cmd == msp.MSP_RAW_GPS:
            return None                                               # silent: a timeout
        return frame(cmd, b"", ok=False)


class FakeSerial:
    """The subset of serial.Serial that MSPLink uses, wired to a FakeFC."""
    instances = []
    locked = set()                             # ports another process holds: opening one raises, as pyserial's exclusive lock does

    def __init__(self, port, baudrate, timeout=0.02, write_timeout=0.5, exclusive=True, **kw):
        if port in FakeSerial.locked:
            raise serial.SerialException(f"[Errno 11] could not exclusively lock port {port}: [Errno 11] Resource temporarily unavailable")
        self.port, self.baudrate, self.timeout = port, baudrate, timeout
        self.is_open = True
        self.fc = FakeFC()
        self._rx = bytearray()
        self._req = bytearray()
        self._cv = threading.Condition()
        FakeSerial.instances.append(self)

    @property
    def in_waiting(self):
        with self._cv:
            return len(self._rx)

    def read(self, n=1):
        with self._cv:
            if not self._rx:
                self._cv.wait(self.timeout)
            out = bytes(self._rx[:n])
            del self._rx[:n]
            return out

    def write(self, data):
        self._req.extend(data)
        for cmd, _ in parse_requests(self._req):
            reply = self.fc.reply(cmd)
            if reply is None or FakeFC.silent:
                continue
            delay = self.fc.serve_at(time.monotonic()) - time.monotonic()
            timer = threading.Timer(max(0.0, delay), self._deliver, [reply])
            timer.daemon = True
            timer.start()
        return len(data)

    def _deliver(self, reply):
        with self._cv:
            self._rx.extend(reply)
            self._cv.notify_all()

    def reset_input_buffer(self):
        with self._cv:
            self._rx.clear()

    def reset_output_buffer(self):
        pass

    def close(self):
        self.is_open = False
