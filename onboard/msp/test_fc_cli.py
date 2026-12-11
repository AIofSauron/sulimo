#!/usr/bin/env python3
"""fc_cli.py against a fake Betaflight that speaks MSP until it sees '#', then the CLI,
then reboots on save/exit and comes back speaking MSP. No hardware.

    python3 test_fc_cli.py

The fake (FakeFC, FakeSerial, install()) is importable by other tests: it also answers
MSP_RAW_IMU with an accelerometer whose true raw offsets are known, minus whatever
`acc_calibration` the FC currently holds, divided by 8 raw units per MSP count, which is
exactly what Betaflight does for a 4096 LSB/g sensor.
"""
import os
import random
import re
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import msp  # noqa: E402
import fc_cli  # noqa: E402

RAW_PER_COUNT = 8                      # acc_1G 4096 -> MSP scale 8
TRUE_RAW_OFFSET = [96, -160, 48]       # sensor offsets in raw units (= 12, -20, 6 MSP counts)
SIDE_G = {"zup": (2, 1), "zdown": (2, -1), "xup": (0, 1), "xdown": (0, -1), "yup": (1, 1), "ydown": (1, -1)}


def frame(cmd, payload=b""):
    body = bytes((len(payload), cmd)) + payload
    crc = 0
    for b in body:
        crc ^= b
    return b"$M>" + body + bytes((crc,))


class FakeFC:
    """State shared across serial opens: settings survive a reboot only after `save`."""

    # Frodo's aux table (fc_config/frodo/2026-09-17_3_mask15_all_sticks): ARM on AUX1,
    # MSP OVERRIDE on AUX5, ANGLE always on
    AUX = ["aux 0 0 0 1600 2100 0 0", "aux 1 40 6 1050 2100 0 0", "aux 2 41 2 1600 2100 0 0",
           "aux 3 43 5 1600 2100 0 0", "aux 4 50 4 1700 2100 0 0", "aux 5 1 4 900 2100 0 0"]

    def __init__(self):
        self.saved = {"acc_calibration": [37, -12, 250, 1], "msp_override_channels_mask": [4]}
        self.ram = dict(self.saved)
        self.rebooting_until = 0.0
        self.saves = 0
        self.log = []
        self.side = "zup"                   # which way up the (fake) drone is
        self.noise = 2.0                    # MSP counts, 1 sigma
        self.rng = random.Random(7)

    def raw_imu_counts(self):
        axis, sign = SIDE_G[self.side]
        raw = list(TRUE_RAW_OFFSET)
        raw[axis] += sign * 4096
        zero = self.ram["acc_calibration"][:3]
        acc = [int(round((raw[i] - zero[i]) / RAW_PER_COUNT + self.rng.gauss(0, self.noise))) for i in range(3)]
        gyro = [int(round(self.rng.gauss(0, 3.0))) for _ in range(3)]
        return acc, gyro, [0, 0, 0]


class FakeSerial:
    def __init__(self, port, baudrate, timeout=0.05, write_timeout=1.0, exclusive=True, **kw):
        self.fc = FAKE
        self.timeout = timeout
        self.is_open = True
        self.mode = "msp"
        self.rx = bytearray()
        self.req = bytearray()
        self.cv = threading.Condition()
        if time.monotonic() < self.fc.rebooting_until:
            raise OSError("port busy: FC rebooting")
        self.fc.ram = dict(self.fc.saved)         # a fresh open follows a reboot

    @property
    def in_waiting(self):
        with self.cv:
            return len(self.rx)

    def read(self, n=1):
        with self.cv:
            if not self.rx:
                self.cv.wait(self.timeout)
            out = bytes(self.rx[:n]); del self.rx[:n]
            return out

    def _emit(self, data):
        with self.cv:
            self.rx.extend(data); self.cv.notify_all()

    def write(self, data):
        if time.monotonic() < self.fc.rebooting_until:
            return len(data)
        if self.mode == "msp":
            if data.startswith(b"#"):
                self.mode = "cli"
                self._emit(b"\r\nEntering CLI Mode, type 'exit' to return, or 'help'\r\n# ")
                return len(data)
            self.req.extend(data)
            while len(self.req) >= 6 and self.req[:3] == b"$M<":
                size, cmd = self.req[3], self.req[4]
                if len(self.req) < 6 + size:
                    break
                del self.req[:6 + size]
                self._msp(cmd)
            return len(data)
        # CLI mode: whole lines
        self.req.extend(data)
        while b"\n" in self.req:
            line, _, rest = bytes(self.req).partition(b"\n")
            self.req = bytearray(rest)
            self._cli(line.decode("ascii", "replace").strip())
        return len(data)

    def _msp(self, cmd):
        if cmd == msp.MSP_FC_VARIANT:
            self._emit(frame(cmd, b"BTFL"))
        elif cmd == msp.MSP_API_VERSION:
            self._emit(frame(cmd, bytes([0, 1, 45])))
        elif cmd == msp.MSP_FC_VERSION:
            self._emit(frame(cmd, bytes([4, 4, 3])))
        elif cmd == msp.MSP_RAW_IMU:
            acc, gyro, mag = self.fc.raw_imu_counts()
            self._emit(frame(cmd, struct.pack("<9h", *acc, *gyro, *mag)))
        elif cmd == msp.MSP_STATUS:
            # disarmed, ANGLE box bit 1 set, no arming blockers
            self._emit(frame(cmd, struct.pack("<HHHIB", 250, 0, 0b11, 1 << 1, 0) + struct.pack("<HH", 21, 125)
                             + bytes([0]) + bytes([26]) + struct.pack("<I", 0) + bytes([0])))
        else:
            self._emit(b"$M!" + bytes((0, cmd, cmd)))

    def _cli(self, line):
        self.fc.log.append(line)
        out = line + "\r\n"                        # the FC echoes the command
        m = re.match(r"get (\S+)$", line)
        if m:
            name = m.group(1)
            if name in self.fc.ram:
                out += f"{name} = {','.join(str(v) for v in self.fc.ram[name])}\r\nAllowed range: -32768 - 32767\r\n"
            else:
                out += "###ERROR IN get: INVALID NAME: " + name + "###\r\n"
        elif line.startswith("set "):
            m = re.match(r"set (\S+)\s*=\s*(.+)$", line)
            name, val = m.group(1), m.group(2)
            if name in self.fc.ram:
                self.fc.ram[name] = [int(v) for v in val.split(",")]
                out += f"{name} set to {val}\r\n"
            else:
                out += "###ERROR IN set: INVALID NAME###\r\n"
        elif line == "save":
            self.fc.saved = dict(self.fc.ram); self.fc.saves += 1
            self._emit((out + "\r\n# saving\r\n\r\nRebooting").encode())
            self.fc.rebooting_until = time.monotonic() + 0.5
            self.mode = "dead"
            return
        elif line == "exit":
            self._emit((out + "\r\n# leaving CLI mode, unsaved changes lost\r\n\r\nRebooting").encode())
            self.fc.rebooting_until = time.monotonic() + 0.5
            self.mode = "dead"
            return
        elif line == "status":
            out += "MCU F7 Clock=216MHz, Vref=3.3V, Core temp=41degC\r\nArming disable flags: RXLOSS CLI MSP\r\n"
        elif line == "version":
            out += "# Betaflight / STM32F7X2 (S7X2) 4.4.3 Nov 25 2023 / 15:31:26 (738127e7e) MSP API: 1.45\r\n"
        elif line == "aux":
            out += "\r\n".join(self.fc.AUX) + "\r\n"
        elif line in ("dump all", "diff all"):
            # the shape fc_backup checks: dump all >= 500 lines, diff all >= 5 ending in save
            settings = [f"set {k} = {','.join(str(v) for v in vals)}" for k, vals in sorted(self.fc.ram.items())]
            lines = ["# dump all", "# version", "# Betaflight / STM32F7X2 (S7X2) 4.4.3", "", "# aux"] + self.fc.AUX + [""]
            if line == "dump all":
                lines += [f"set fake_setting_{i} = 0" for i in range(520)]
            lines += ["# master"] + settings + ["", "save"]
            out += "\r\n".join(lines) + "\r\n"
        self._emit((out + "\r\n# ").encode())

    def reset_input_buffer(self):
        with self.cv:
            self.rx.clear()

    def reset_output_buffer(self):
        pass

    def close(self):
        self.is_open = False


FAKE = FakeFC()


def install():
    """Point fc_cli and msp at the fake serial port; returns the shared FakeFC."""
    fc_cli.serial.Serial = FakeSerial
    msp.serial.Serial = FakeSerial
    return FAKE


if __name__ == "__main__":
    fails = []

    def chk(cond, label, extra=""):
        print(("PASS " if cond else "FAIL ") + label + (f"  {extra}" if extra else ""))
        if not cond:
            fails.append(label)

    install()
    t0 = time.monotonic()
    vals = fc_cli.read_setting("FAKE", 115200, "acc_calibration")
    chk(vals == [37, -12, 250, 1], "read_setting parses the array", vals)
    chk(FAKE.log[-2:] == ["get acc_calibration", "exit"], "read leaves the CLI with exit (no save)", FAKE.log[-2:])
    chk(FAKE.saves == 0, "reading never saves")

    back = fc_cli.write_settings("FAKE", 115200, {"acc_calibration": [0, 0, 0, 1]})
    chk(back == {"acc_calibration": [0, 0, 0, 1]}, "write_settings sets, saves, and reads back after the reboot", back)
    chk(FAKE.saved["acc_calibration"] == [0, 0, 0, 1] and FAKE.saves == 1, "the value survived the reboot (EEPROM)")
    chk("set acc_calibration = 0,0,0,1" in FAKE.log and FAKE.log[FAKE.log.index("set acc_calibration = 0,0,0,1") + 1] == "save",
        "set is followed by save")

    with fc_cli.BetaflightCli("FAKE", 115200) as cli:
        try:
            cli.get("no_such_setting")
            chk(False, "unknown setting raises")
        except fc_cli.CliError:
            chk(True, "unknown setting raises")
        chk(cli.status_armed() is False, "status: disarmed")
    chk(fc_cli.wait_for_msp("FAKE", 115200) == "BTFL", "wait_for_msp returns once the FC answers")

    link = msp.MSPLink("FAKE", 115200, timeout=0.3).open()
    acc, _, _ = link.raw_imu()
    link.close()
    chk(abs(acc[2] - (512 + 6)) < 8 and abs(acc[0] - 12) < 8, "fake IMU: zeroed FC shows the true offsets in counts", acc)
    chk(time.monotonic() - t0 < 30, "runs in reasonable time", f"{time.monotonic() - t0:.1f} s")
    chk(fc_cli.parse_value("12") == 12 and fc_cli.parse_value("BETAFLIGHT") == "BETAFLIGHT" and fc_cli.parse_value("1, 2,3") == [1, 2, 3],
        "parse_value: scalar, text, array with spaces")

    print()
    if fails:
        print("FAILURES:", ", ".join(fails)); sys.exit(1)
    print("ALL PASS")
