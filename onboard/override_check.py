#!/usr/bin/env python3
"""Guided MSP override bench test with the pilot's transmitter. PROPS OFF.

    ~/target/override_check.py                 # every step, prompts on the console
    ~/target/override_check.py --steps 4       # only the staleness step
    python3 onboard/override_check.py --fake   # laptop: scripted pilot, no hardware

The FC must have the msp_override_channels_mask given by --mask (4, throttle only, by default; bits are receiver channels AETR) and the MSP OVERRIDE mode on a switch
(TODO 3). The logger service must be stopped (one process owns the UART). Each step
says what the pilot does, detects it from MSP_STATUS / MSP_RC (Enter skips a wait), and
records PASS/FAIL with the numbers. Results go to ~/flightlogs/NNNN_override_check.json.

    1 radio map      override off; the pilot moves each stick end to end and flips every
                     switch except ARM: which channels move, and their ranges
    2 sticks follow  override on; the Jetson sweeps the four sticks: the FC echoes them,
                     the AUX channels stay with the radio
    3 handback       override off while the Jetson still streams: the sticks return to
                     the radio and OVERRIDE leaves the active modes
    4 staleness      override on; a distinctive frame, then the Jetson stops sending but
                     keeps reading: do the sticks revert to the radio or freeze?
    5 pilot arms     override on, the Jetson streams throttle minimum; the pilot arms
                     (motors spin, props off) and disarms with the ARM switch

MSP_RC reads back in Betaflight's function order (roll, pitch, yaw, throttle, aux);
MSP_SET_RAW_RC is sent in receiver order (AETR).
"""
import argparse
import json
import math
import os
import select
import struct
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, "msp"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from msp import (MSPLink, MSPError, MSPTimeout, MSP_BOXIDS, MSP_RC, MSP_STATUS,   # noqa: E402
                 box_names_from_ids)
from msp_rc import RCTransmitter                                                # noqa: E402
import run_dirs                                                                 # noqa: E402

FN = ("roll", "pitch", "yaw", "throttle")
FN_TO_RAW = (0, 1, 3, 2)              # function index -> AETR index
DISTINCT = dict(roll=0.4, pitch=-0.4, yaw=0.4, throttle=0.15)   # 1700 1300 1700 1150 us
TOL_US = 30


def mono():
    return time.monotonic()


def parse_status(p):
    _cyc, _i2c, _sens, flags, _pid = struct.unpack_from("<HHHIB", p, 0)
    return flags


class Bench:
    def __init__(self, a):
        self.a = a
        self.step = "SETUP"
        self.t_step = mono()
        self.results = []
        self.rc = None
        self.rc_t = 0.0
        self.flags = 0
        self.flags_t = 0.0
        self.boxes = []
        self.arm_bit = 0
        self.tx = None
        self._running = True
        if a.fake:
            from seqlib.fakes import FakeLink, FakePilot
            pilot = FakePilot("none")
            pilot.rules = FAKE_PILOT
            self.link = FakeLink(pilot=pilot, phase_fn=lambda: (self.step, self.t_step), mask=a.mask)
        else:
            self.link = MSPLink(a.port, a.baud).open()

    # -- reading ------------------------------------------------------------------------
    def start_reader(self):
        try:
            self.boxes = box_names_from_ids(self.link.request(MSP_BOXIDS, timeout=1.0, retries=2))
        except (MSPError, MSPTimeout) as e:
            sys.exit(f"no MSP_BOXIDS reply: {e}. Is the logger service stopped and the FC powered?")
        self.arm_bit = self.boxes.index("ARM") if "ARM" in self.boxes else 0
        threading.Thread(target=self._read, daemon=True).start()
        t_end = mono() + 3.0
        while (self.rc is None or not self.flags_t) and mono() < t_end:
            time.sleep(0.05)
        if self.rc is None:
            sys.exit("no MSP_RC reply")

    def _read(self):
        n = 0
        while self._running:
            n += 1
            try:
                if n % 2:
                    p = self.link.request(MSP_RC, timeout=0.1, retries=0)
                    self.rc = list(struct.unpack(f"<{len(p) // 2}H", p[: len(p) // 2 * 2]))
                    self.rc_t = mono()
                else:
                    self.flags = parse_status(self.link.request(MSP_STATUS, timeout=0.1, retries=0))
                    self.flags_t = mono()
            except MSPTimeout:
                pass
            except (MSPError, OSError) as e:
                print(f"link error: {e!r}", flush=True)
                self._running = False
            time.sleep(0.01)

    def override_on(self):
        return any("OVERRIDE" in b.upper() for i, b in enumerate(self.boxes) if self.flags & (1 << i))

    def armed(self):
        return bool(self.flags & (1 << self.arm_bit))

    def modes(self):
        return [b for i, b in enumerate(self.boxes) if self.flags & (1 << i)]

    # -- writing ------------------------------------------------------------------------
    def stream(self, **sticks):
        if self.tx is None:
            self.tx = RCTransmitter(self.link, rate_hz=self.a.rc_hz, max_throttle=0.2, command_timeout_s=1.0)
            self.tx.set_control(**sticks)
            self.tx.start()
            self.tx.wait_until_streaming(2.0)
        else:
            self.tx.set_control(**sticks)

    def stop_stream(self):
        if self.tx is not None:
            self.tx.close(disarm_hold_s=0.0)
            self.tx = None

    def sent_fn(self):
        """What the Jetson is sending, in function order."""
        snap = self.tx.snapshot()
        return [snap[FN_TO_RAW[i]] for i in range(4)]

    # -- console ------------------------------------------------------------------------
    def begin(self, step, text):
        self.step, self.t_step = step, mono()
        print(f"\n=== {step}\n    PILOT: {text}", flush=True)

    def wait_for(self, what, cond, timeout_s, keep=None):
        """Wait until cond() or Enter or the timeout; keep() is called each 50 ms."""
        print(f"    waiting for: {what} (Enter skips, {timeout_s:.0f} s max)", flush=True)
        t_end = mono() + timeout_s
        while mono() < t_end:
            if keep:
                keep()
            if cond():
                return True
            if not self.a.fake and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                return False
            time.sleep(0.05)
        return False

    def record(self, name, ok, detail):
        self.results.append({"step": name, "pass": bool(ok), "detail": detail})
        print(f"    {'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    # -- steps ----------------------------------------------------------------------------
    def s1_radio_map(self):
        self.begin("S1_RADIO_MAP", "override OFF. Move each stick end to end, then flip every switch "
                                   "EXCEPT ARM, one at a time. Press Enter when done.")
        if not self.wait_for("override off", lambda: not self.override_on(), 30):
            self.record("radio map", False, "override is on")
            return
        lo = list(self.rc)
        hi = list(self.rc)
        t_end = mono() + self.a.map_s
        while mono() < t_end:
            rc = self.rc
            for i, v in enumerate(rc[: len(lo)]):
                lo[i], hi[i] = min(lo[i], v), max(hi[i], v)
            if not self.a.fake and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                sys.stdin.readline()
                break
            time.sleep(0.02)
        names = list(FN) + [f"AUX{i}" for i in range(1, len(lo) - 3)]
        moved = {names[i]: (lo[i], hi[i]) for i in range(len(lo)) if hi[i] - lo[i] > 100}
        still = [names[i] for i in range(len(lo)) if hi[i] - lo[i] <= 100]
        sticks_ok = all(n in moved for n in FN)
        self.record("radio map", sticks_ok or self.a.fake,
                    f"moved {moved}; did not move {still}; modes seen {self.modes()}")

    def s2_follow(self):
        self.begin("S2_FOLLOW", "flip override ON. Hands off the sticks.")
        if not self.wait_for("OVERRIDE active", self.override_on, 60):
            self.record("sticks follow", False, "override never became active")
            return
        radio_aux = list(self.rc[4:])
        t0 = mono()
        worst = [0, 0, 0, 0]
        n = 0
        while mono() - t0 < 6.0:
            ph = 2 * math.pi * 0.25 * (mono() - t0)
            self.stream(roll=0.3 * math.sin(ph), pitch=0.3 * math.cos(ph), yaw=-0.3 * math.sin(ph),
                        throttle=0.1 + 0.05 * math.sin(ph))
            time.sleep(0.05)
            if mono() - t0 > 1.0 and mono() - self.rc_t < 0.1:
                sent, got = self.sent_fn(), self.rc[:4]
                worst = [max(w, abs(s - g)) for w, s, g in zip(worst, sent, got)]
                n += 1
        follows = [i for i in range(4) if worst[i] <= 60]
        expect = [i for i in range(4) if self.a.mask & (1 << FN_TO_RAW[i])]
        aux_same = all(abs(a - b) < 60 for a, b in zip(radio_aux[:4], self.rc[4:8]))
        ok = n > 10 and follows == expect
        self.record("sticks follow", ok,
                    f"the FC follows the Jetson on {[FN[i] for i in follows]}, expected {[FN[i] for i in expect]} "
                    f"for mask {self.a.mask} read as receiver channels (roll, pitch, throttle, yaw); worst "
                    f"|FC - sent| {dict(zip(FN, worst))} us over {n} reads (a stick that is not overridden shows the "
                    f"sweep amplitude); AUX1-4 unchanged: {aux_same}")
        if not ok and n > 10:
            fn_expect = [i for i in range(4) if self.a.mask & (1 << i)]
            if follows == fn_expect:
                print("    NOTE: this matches the mask read in FUNCTION order (roll, pitch, yaw, throttle), not "
                      "receiver channels. Review the FC receiver/override config before changing the FC.", flush=True)

    def s3_handback(self):
        self.begin("S3_HANDBACK", "sticks centred, throttle LOW. Flip override OFF now.")
        self.stream(**DISTINCT)
        if not self.wait_for("OVERRIDE inactive", lambda: not self.override_on(), 60, keep=lambda: self.stream(**DISTINCT)):
            self.record("handback", False, "override never went off")
            return
        t_end = mono() + 1.5
        while mono() < t_end:
            self.stream(**DISTINCT)
            time.sleep(0.05)
        sent, got = self.sent_fn(), self.rc[:4]
        back = {FN[i]: (got[i], sent[i]) for i in range(4)}
        mine = [i for i in range(4) if self.a.mask & (1 << FN_TO_RAW[i])]
        ok = all(abs(got[i] - sent[i]) > TOL_US for i in mine) and not self.override_on()
        self.record("handback", ok, f"(FC, Jetson) per stick {back}; modes {self.modes()}")
        self.stop_stream()

    def s4_staleness(self):
        self.begin("S4_STALENESS", "sticks centred, throttle LOW. Flip override ON and leave it on.")
        self.stream(**DISTINCT)
        if not self.wait_for("OVERRIDE active", self.override_on, 60, keep=lambda: self.stream(**DISTINCT)):
            self.record("staleness", False, "override never became active")
            self.stop_stream()
            return
        t_end = mono() + 1.5
        while mono() < t_end:
            self.stream(**DISTINCT)
            time.sleep(0.05)
        sent = self.sent_fn()
        mine = [i for i in range(4) if self.a.mask & (1 << FN_TO_RAW[i])]
        echo = all(abs(self.rc[i] - sent[i]) <= TOL_US for i in mine)
        self.stop_stream()
        t_stop = mono()
        print("    Jetson stopped sending; reading for 5 s", flush=True)
        trace = []
        t_revert = None
        while mono() - t_stop < 5.0:
            if mono() - self.rc_t < 0.1:
                got = self.rc[:4]
                trace.append((round(mono() - t_stop, 3), got))
                if t_revert is None and all(abs(got[i] - sent[i]) > TOL_US for i in mine):
                    t_revert = mono() - t_stop
            time.sleep(0.05)
        verdict = (f"REVERTS to the radio {t_revert:.2f} s after the last frame" if t_revert is not None
                   else "FREEZES on the last MSP frame for 5 s")
        self.record("staleness", echo and t_revert is not None,
                    f"echo before stop {echo}; {verdict}; override still on {self.override_on()}")
        self.results[-1]["trace"] = trace[::4]
        self.begin("S4_END", "flip override OFF.")
        self.wait_for("OVERRIDE inactive", lambda: not self.override_on(), 60)

    def s5_pilot_arms(self):
        self.begin("S5_ARM_WAIT_OVERRIDE", "PROPS OFF. Throttle low. Flip override ON.")
        idle = dict(roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0)
        self.stream(**idle)
        if not self.wait_for("OVERRIDE active", self.override_on, 60, keep=lambda: self.stream(**idle)):
            self.record("pilot arms", False, "override never became active")
            self.stop_stream()
            return
        self.begin("S5_ARM", "ARM now with the ARM switch (motors will spin, props off).")
        armed = self.wait_for("armed", self.armed, 60, keep=lambda: self.stream(**idle))
        if not armed:
            self.record("pilot arms", False, f"never armed; modes {self.modes()}")
            self.stop_stream()
            return
        self.begin("S5_DISARM", "wait 3 s, then DISARM with the ARM switch (the Jetson keeps streaming).")
        t_armed = mono()
        disarmed = self.wait_for("disarmed", lambda: mono() - t_armed > 3.0 and not self.armed(), 60,
                                 keep=lambda: self.stream(**idle))
        self.record("pilot arms", armed and disarmed,
                    f"armed through override: {armed}; ARM switch disarmed while streaming: {disarmed}")
        self.stop_stream()
        self.begin("S5_END", "flip override OFF.")
        self.wait_for("OVERRIDE inactive", lambda: not self.override_on(), 60)

    def close(self):
        self.stop_stream()
        self._running = False
        time.sleep(0.2)
        self.link.close()


# The laptop pilot for --fake: one rule per prompt, in step order.
FAKE_PILOT = [
    ("S2_FOLLOW", 0.5, "override_on"),
    ("S3_HANDBACK", 0.5, "override_off"),
    ("S4_STALENESS", 0.5, "override_on"),
    ("S4_END", 0.5, "override_off"),
    ("S5_ARM_WAIT_OVERRIDE", 0.5, "override_on"),
    ("S5_ARM", 0.5, "arm"),
    ("S5_DISARM", 3.5, "disarm"),
    ("S5_END", 0.5, "override_off"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--steps", default="1,2,3,4,5")
    ap.add_argument("--mask", type=int, default=4,
                    help="the FC's msp_override_channels_mask, receiver channels AETR: 4 = throttle only, "
                         "15 = all four sticks")
    ap.add_argument("--rc-hz", type=float, default=25.0)
    ap.add_argument("--map-s", type=float, default=40.0, help="step 1: how long to record the radio at most")
    ap.add_argument("--out", default="~/flightlogs")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)
    if a.fake:
        a.map_s = 1.0
    steps = [int(s) for s in a.steps.split(",") if s.strip()]

    b = Bench(a)
    code = 1
    try:
        b.start_reader()
        print(f"modes: {b.boxes}; active now {b.modes()}; channels {len(b.rc)}", flush=True)
        fns = {1: b.s1_radio_map, 2: b.s2_follow, 3: b.s3_handback, 4: b.s4_staleness, 5: b.s5_pilot_arms}
        for s in steps:
            fns[s]()
        code = 0 if all(r["pass"] for r in b.results) else 1
    except KeyboardInterrupt:
        print("\ninterrupted", flush=True)
    finally:
        b.close()
        path = run_dirs.next_run_path(a.out, "override_check", ".json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"boxes": b.boxes, "results": b.results, "args": vars(a)}, f, indent=1)
        print("\n" + "\n".join(f"  {'PASS' if r['pass'] else 'FAIL'}  {r['step']}" for r in b.results), flush=True)
        print(f"saved {path}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
