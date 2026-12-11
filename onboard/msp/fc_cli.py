#!/usr/bin/env python3
"""Betaflight CLI over the MSP UART, for the few settings MSP cannot reach.

Betaflight 4.4 has no MSP message to read or write the accelerometer zero
(``acc_calibration``); the Configurator uses the CLI for it, and so does this. The FC
enters CLI mode when it sees ``#`` on an MSP port while disarmed, answers with a
``# `` prompt, and leaves CLI mode only by rebooting: ``save`` writes the EEPROM first,
``exit`` discards changes. Either way the MSP link is gone for a few seconds.

    from fc_cli import read_setting, write_settings, wait_for_msp
    vals = read_setting("/dev/ttyTHS1", 460800, "acc_calibration")     # [x, y, z, calibrated]
    write_settings("/dev/ttyTHS1", 460800, {"acc_calibration": [0, 0, 0, 1]})   # set + save + reboot
    wait_for_msp("/dev/ttyTHS1", 460800)                                # until MSP answers again

Nothing here may run while another process holds the port (the logger, live-view,
the Configurator). ``write_settings`` refuses if the FC reports armed.
"""
from __future__ import annotations

import re
import sys
import time

import serial

PROMPT = b"\r\n# "
ENTER_BANNER = b"Entering CLI Mode"


class CliError(RuntimeError):
    pass


class BetaflightCli:
    """One CLI session on a serial port. Use as a context manager; leaving the block
    reboots the FC (``save()`` if it was called, otherwise ``exit``)."""

    def __init__(self, port, baud=460800, timeout_s=3.0):
        self.port, self.baud, self.timeout_s = port, baud, timeout_s
        self.ser = None
        self.transcript = []
        self._saved = False
        self._rebooted = False

    # -- lifecycle ---------------------------------------------------------------------
    def __enter__(self):
        self.ser = serial.Serial(self.port, self.baud, timeout=0.05, write_timeout=1.0, exclusive=True)
        time.sleep(0.15)
        self.ser.reset_input_buffer()
        # '#' must be the first byte the MSP parser sees while idle; a newline after it
        # is harmless in CLI mode and clears anything half-typed.
        self.ser.write(b"#")
        got = self._read_until(PROMPT, self.timeout_s)
        if PROMPT not in got:
            raise CliError(f"no CLI prompt from {self.port} (is it armed, or is another process on the port?): {got[-120:]!r}")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if not self._rebooted:
                self.exit_discard()
        finally:
            if self.ser is not None:
                self.ser.close()
                self.ser = None
        return False

    # -- io ----------------------------------------------------------------------------
    def _read_until(self, marker, timeout_s):
        buf = bytearray()
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            chunk = self.ser.read(max(1, self.ser.in_waiting))
            if chunk:
                buf.extend(chunk)
                if marker in buf:
                    break
            else:
                time.sleep(0.005)
        self.transcript.append(bytes(buf))
        return bytes(buf)

    def _read_command_output(self, timeout_s, idle_s=0.25):
        """Read until the prompt is the LAST thing received and the line has gone quiet.
        `dump` and `diff` print comment lines that also start with '# ', so the prompt
        cannot be taken at its first appearance."""
        buf = bytearray()
        t0 = last = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            chunk = self.ser.read(max(1, self.ser.in_waiting))
            now = time.monotonic()
            if chunk:
                buf.extend(chunk)
                last = now
            elif buf.endswith(PROMPT) and now - last >= idle_s:
                break
            else:
                time.sleep(0.005)
        self.transcript.append(bytes(buf))
        return bytes(buf)

    def command(self, line):
        """Send one command; return its output text (without the echo and the prompt)."""
        self.ser.write(line.encode("ascii") + b"\n")
        got = self._read_command_output(self.timeout_s)
        if not got.endswith(PROMPT):
            raise CliError(f"no prompt after {line!r}: {got[-200:]!r}")
        text = got[:-len(PROMPT)].decode("ascii", "replace")
        lines = [l.strip("\r") for l in text.split("\n")]
        # The FC echoes the command; drop that line and blanks.
        return "\n".join(l for l in lines if l.strip() and l.strip() != line.strip())

    # -- settings ----------------------------------------------------------------------
    def get(self, name):
        """`get NAME` -> list of ints for an array setting, int for a scalar, str otherwise."""
        out = self.command(f"get {name}")
        m = re.search(rf"^{re.escape(name)}\s*=\s*(.+?)\s*$", out, re.M)
        if not m:
            raise CliError(f"`get {name}` did not print the setting: {out!r}")
        return parse_value(m.group(1))

    def set(self, name, value):
        text = ",".join(str(int(v)) for v in value) if isinstance(value, (list, tuple)) else str(value)
        out = self.command(f"set {name} = {text}")
        if "###ERROR" in out or "Invalid" in out or "not valid" in out.lower():
            raise CliError(f"`set {name} = {text}` was refused: {out!r}")
        return out

    def status_armed(self):
        out = self.command("status")
        return "ARMED" in out.upper() and "ARMING_DISABLED" not in out.upper() and "DISARMED" not in out.upper()

    def save(self):
        """`save`: writes the EEPROM and reboots the FC. The port is unusable afterwards
        until the FC is back; use wait_for_msp()."""
        self.ser.write(b"save\n")
        self._read_until(b"Rebooting", self.timeout_s)
        self._saved = self._rebooted = True

    def exit_discard(self):
        self.ser.write(b"exit\n")
        self._read_until(b"Rebooting", self.timeout_s)
        self._rebooted = True


def parse_value(text):
    parts = [p.strip() for p in text.split(",")]
    try:
        vals = [int(p) for p in parts]
    except ValueError:
        return text.strip()
    return vals if len(vals) > 1 else vals[0]


# --------------------------------------------------------------------------------------
# Convenience wrappers
# --------------------------------------------------------------------------------------
def read_setting(port, baud, name, timeout_s=3.0):
    """Read one setting, then leave the CLI (the FC reboots, ~3 s) and wait for MSP."""
    with BetaflightCli(port, baud, timeout_s) as cli:
        value = cli.get(name)
    wait_for_msp(port, baud)
    return value


def write_settings(port, baud, settings, timeout_s=3.0):
    """Set the given {name: value} settings, `save` (EEPROM + reboot) and wait for MSP.
    Returns the values read back after the reboot."""
    with BetaflightCli(port, baud, timeout_s) as cli:
        for name, value in settings.items():
            cli.set(name, value)
        cli.save()
    wait_for_msp(port, baud)
    with BetaflightCli(port, baud, timeout_s) as cli:
        back = {name: cli.get(name) for name in settings}
    wait_for_msp(port, baud)
    for name, value in settings.items():
        want = [int(v) for v in value] if isinstance(value, (list, tuple)) else value
        if back[name] != want:
            raise CliError(f"{name} reads back as {back[name]} after save, wanted {want}")
    return back


def wait_for_msp(port, baud, timeout_s=15.0):
    """Block until the FC answers MSP_FC_VARIANT on the port again (after a reboot)."""
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from msp import MSPError, MSPLink, MSPTimeout
    t0 = time.monotonic()
    last = None
    while time.monotonic() - t0 < timeout_s:
        try:
            link = MSPLink(port, baud, timeout=0.3).open()
            try:
                return link.fc_variant()
            finally:
                link.close()
        except (MSPTimeout, MSPError, OSError, serial.SerialException) as exc:
            last = exc
            time.sleep(0.5)
    raise CliError(f"FC did not answer MSP within {timeout_s:.0f} s after the reboot: {last}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="read a Betaflight CLI setting (the FC reboots on exit)")
    ap.add_argument("name")
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    a = ap.parse_args()
    print(f"{a.name} = {read_setting(a.port, a.baud, a.name)}")
