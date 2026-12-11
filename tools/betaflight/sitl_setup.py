#!/usr/bin/env python3
"""Give a Betaflight SITL a drone's own configuration: its FC's `dump all`, less the board.

    python3 -s tools/betaflight/sitl_setup.py --drone gollum --sitl ~/betaflight-4.4.3/obj/main/betaflight_SITL.elf \
        --work ~/bf_sitl/gollum
    python3 -s tools/betaflight/sitl_setup.py --drone gollum --lockstep \
        --sitl ~/betaflight-4.4.3-lockstep/obj/main/betaflight_SITL.elf --work ~/bf_sitl/gollum_lockstep

The SITL keeps its configuration in eeprom.bin in the directory it runs in (--work). This starts
it there from defaults (an old eeprom.bin is moved aside), types the drone's dump into its CLI
over its first serial port (TCP 5761), saves (the SITL exits on save, as a board reboots), then
starts it again and reads the settings back. The launch then runs the SITL in that directory.

What is taken from the dump, and what is not (the board is the drone's, the SITL is a PC):
  * every `set`, `aux`, `adjrange`, `rxrange`, `rxfail`, `map`, `mixer`, `beeper`, `profile`,
    `rateprofile`: the PIDs, filters, rates, modes, receiver -- the FC's behaviour;
  * not `resource`, `timer`, `dma`, `board_name`, `mcu_id`, `manufacturer_id`, `signature`, the
    VTX and LED tables: the board's wiring;
  * of the serial ports only MSP and the serial receiver (Gollum: MSP on UART2 and UART4, CRSF
    on UART7); the SITL's UART n listens on TCP 5760 + n;
  * features that need hardware the SITL has not got are left off (GPS, OSD, TELEMETRY,
    LED_STRIP, ESC_SENSOR, SERVO_TILT, TRANSPONDER, DISPLAY).
Then, for the SITL (printed, and written beside eeprom.bin as setup.cli):
  * motor_pwm_protocol PWM, dshot_bidir OFF: its motors are a UDP packet, not DShot (so no RPM
    telemetry and no RPM filter); use_unsynced_pwm ON and pid_process_denom 1: synced PWM caps the
    PID loop at the 480 Hz motor rate (config.c raised the divider to 16 against the SITL's gyro),
    and the SITL's gyro runs at the simulator's 1 kHz (build_sitl.sh), so the PID runs at 1 kHz on
    every sample -- the drone's runs at 4 kHz (8 kHz gyro, divider 2). --lockstep (the build of
    build_sitl.sh --lockstep, its gyro at the drone's 8 kHz, speaking DShot with the plant's rotor
    speeds as its telemetry): none of these or the next; the dump's own pid_process_denom, DShot300,
    bidirectional telemetry and idle stand, so the PID runs at the drone's 4 kHz and the RPM filter
    and dynamic idle run as on the drone;
  * min_throttle = 1000 + dshot_idle_value / 10: the same idle as the drone's DShot idle, so a
    motor output reads idle..1 on both;
  * gyro_1_sensor_align CW0: the plant's IMU is already in the board's axes (the drone's chip is
    mounted CW270 on its board);
  * acc_calibration 0,0,0,1: the fake accelerometer has no offset (the drone's trims would bias it).
The CLI's refusals (a name this build has not got) are listed; they are board settings.
"""
import argparse
import glob
import os
import re
import shutil
import socket
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DROP_CMDS = {"resource", "timer", "dma", "board_name", "mcu_id", "manufacturer_id", "signature",
             "vtxtable", "vtx", "led", "color", "mode_color", "batch", "save", "defaults"}
DROP_FEATURES = {"GPS", "OSD", "TELEMETRY", "LED_STRIP", "ESC_SENSOR", "SERVO_TILT", "TRANSPONDER", "DISPLAY"}
FUNCTION_MSP, FUNCTION_RX_SERIAL = 1, 64
CLI_PORT = 5761                                     # UART1: MSP in the SITL's defaults


def newest_dump(drone):
    dirs = sorted(d for d in glob.glob(os.path.join(REPO, "onboard", "fc_config", drone, "*"))
                  if os.path.isfile(os.path.join(d, "dump_all.txt")))
    if not dirs:
        sys.exit("sitl_setup: no onboard/fc_config/%s/*/dump_all.txt" % drone)
    return os.path.join(dirs[-1], "dump_all.txt")


def cli_lines(dump_path, lockstep=False, dshot=False, rate=False):
    """The dump's lines for the SITL, then the SITL's own settings; (lines, notes)."""
    out, notes, idle = [], [], None
    for raw in open(dump_path, encoding="utf-8", errors="replace"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cmd = line.split()[0]
        if cmd in DROP_CMDS:
            continue
        if cmd == "feature":
            name = line.split()[1].lstrip("-")
            if name in DROP_FEATURES and not line.split()[1].startswith("-"):
                notes.append("left off: " + line)
                continue
        if rate and cmd == "aux" and line.split()[2] == "1":       # mode 1 is ANGLE (Gollum: on at every AUX5 value)
            notes.append("left off (--rate): " + line)
            continue
        if cmd == "serial":
            f = line.split()
            if not (int(f[2]) & (FUNCTION_MSP | FUNCTION_RX_SERIAL)):
                notes.append("left off: " + line)
                continue
        m = re.match(r"set dshot_idle_value = (\d+)", line)
        if m:
            idle = int(m.group(1))
        out.append(line)
    if idle is None:
        sys.exit("sitl_setup: the dump has no dshot_idle_value")
    sitl = []
    if not (lockstep or dshot):
        # PWM, min_throttle standing in for the DShot idle: the quadcopter of quad_plant.hpp inverts
        # that chain. With --dshot or --lockstep the SITL speaks DShot and takes the plant's rotor
        # speeds as its telemetry (dshot.patch), so the dump's protocol, telemetry and idle stand
        sitl += ["set motor_pwm_protocol = PWM", "set dshot_bidir = OFF", "set use_unsynced_pwm = ON",
                 "set min_throttle = %d" % (1000 + round(idle / 10)), "set max_throttle = 2000", "set min_command = 1000"]
    if not lockstep:
        sitl.append("set pid_process_denom = 1")   # the real-time build's gyro is the packets' 1 kHz
    sitl += ["set gyro_1_sensor_align = CW0", "set gyro_1_align_roll = 0", "set gyro_1_align_pitch = 0",
             "set gyro_1_align_yaw = 0", "set acc_calibration = 0,0,0,1"]
    return out + sitl, notes, sitl


class Cli:
    def __init__(self, port, timeout=10.0):
        t0 = time.time()
        while True:
            try:
                self.s = socket.create_connection(("127.0.0.1", port), timeout=1.0)
                break
            except OSError:
                if time.time() - t0 > timeout:
                    raise
                time.sleep(0.2)
        self.s.settimeout(0.2)
        self.buf = b""
        self.send("#", wait="# ")

    def send(self, line, wait="\r\n# ", timeout=3.0):
        """One line, then its reply up to the prompt. One at a time: the SITL's serial receive
        buffer drops what a burst of lines overflows (measured: 20 lines at once lost some)."""
        self.s.sendall((line + "\r\n").encode() if line != "#" else b"#")
        t0, got = time.time(), b""
        while time.time() - t0 < timeout and not got.endswith(wait.encode()):
            try:
                got += self.s.recv(4096)
            except socket.timeout:
                pass
        return got.decode(errors="replace")

    def close(self):
        self.s.close()


def start_sitl(elf, work, log):
    return subprocess.Popen([elf], cwd=work, stdout=log, stderr=subprocess.STDOUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drone", help="onboard/fc_config/<drone>/<newest>/dump_all.txt")
    ap.add_argument("--dump", help="a dump_all.txt instead of --drone's newest")
    ap.add_argument("--sitl", required=True, help="betaflight_SITL.elf (tools/betaflight/build_sitl.sh)")
    ap.add_argument("--work", required=True, help="the SITL's directory: eeprom.bin, setup.cli, setup.log")
    ap.add_argument("--lockstep", action="store_true",
                    help="for build_sitl.sh --lockstep's build (8 kHz gyro): the dump's pid_process_denom and DShot stand")
    ap.add_argument("--dshot", action="store_true",
                    help="the real-time build flying the dump's DShot (for native/sim/plant.hpp, which gives it rotor speeds)")
    ap.add_argument("--rate", action="store_true",
                    help="the FC in RATE (acro) mode: the dump's ANGLE aux ranges left out (Gollum's holds ANGLE on "
                         "at every AUX5 value), for the stack's --fc-mode acro")
    a = ap.parse_args()
    dump = a.dump or (newest_dump(a.drone) if a.drone else sys.exit("sitl_setup: --drone or --dump"))
    work = os.path.abspath(os.path.expanduser(a.work))
    elf = os.path.abspath(os.path.expanduser(a.sitl))
    os.makedirs(work, exist_ok=True)
    lines, notes, sitl = cli_lines(dump, a.lockstep, a.dshot, a.rate)
    with open(os.path.join(work, "setup.cli"), "w") as f:
        f.write("# from %s\n" % os.path.relpath(dump, REPO) + "\n".join(lines) + "\n")
    print("sitl_setup: %d lines from %s" % (len(lines), os.path.relpath(dump, REPO)))
    for n in notes:
        print("  " + n)
    print("  the SITL's own: " + "; ".join(s[4:] for s in sitl))
    ee = os.path.join(work, "eeprom.bin")
    if os.path.exists(ee):
        shutil.move(ee, ee + ".old")

    log = open(os.path.join(work, "setup.log"), "w")
    p = start_sitl(elf, work, log)
    refused = []
    try:
        cli = Cli(CLI_PORT)
        for line in lines:
            r = cli.send(line)
            if "ERROR" in r or "Invalid" in r or "invalid" in r:
                refused.append((line, r.strip().splitlines()[-2] if len(r.strip().splitlines()) > 1 else r.strip()))
        cli.s.sendall(b"save\r\n")
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
    # the refusals that change how it flies, named; the board's peripherals counted
    flight = [l for l, _ in refused if re.match(r"set (rpm_filter|dyn_idle|dyn_notch|dshot)", l)]
    print("sitl_setup: saved %s (%d bytes); %d lines refused, of which %d change the flight (the rest: OSD, GPS, "
          "blackbox, VTX, LED, telemetry, SPI receivers):" % (ee, os.path.getsize(ee), len(refused), len(flight)))
    for name in sorted({l.split()[1] for l in flight}):
        print("  " + name)
    if not (a.lockstep or a.dshot):
        # with --dshot / --lockstep, dshot.patch gives the SITL DShot, its telemetry and the dynamic notch, and the dump's
        # settings for them are taken (the `get` lines above read them back)
        print("  (rpm_filter_*, dyn_idle_*: no DShot telemetry in this PWM SITL; dyn_notch_*: --dshot or --lockstep for them)")
    with open(os.path.join(work, "setup_refused.txt"), "w") as f:
        f.write("\n".join("%s\t%s" % (l, w) for l, w in refused) + "\n")

    # read back what the stack and the plant depend on
    p = start_sitl(elf, work, log)
    try:
        cli = Cli(CLI_PORT)
        for q in ("serial", "aux", "get pid_profile_index", "get pid_process_denom", "get dshot_bidir", "get dyn_idle_min_rpm",
                  "get rpm_filter_harmonics", "get p_roll", "get thrust_linear", "get motor_pwm_protocol",
                  "get min_throttle", "get serialrx_provider", "get msp_override_channels_mask", "get gyro_1_sensor_align",
                  "feature"):
            r = cli.send(q)
            body = [l for l in r.splitlines() if l.strip() and not l.strip().startswith("#") and l.strip() != q]
            print("  %s: %s" % (q, " | ".join(x.strip() for x in body[:8])))
        cli.s.sendall(b"exit\r\n")
        time.sleep(0.5)
    finally:
        p.terminate()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


if __name__ == "__main__":
    main()
