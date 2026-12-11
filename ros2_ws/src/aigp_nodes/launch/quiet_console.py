"""The drone launch's console (2026-12-10, Alexander): the run's facts in four lines, then one line when something is done, and every
warning and error. `verbose:=true` on the launch is the console as it was before; nothing else changes with it (events.txt, the flight
log and resolved_run.json are the same either way).

    target lap   12.31 s / 12.28 s
    drone        gimli, PROPS ON
    camera       25 deg
    detector     ML + GSC
    preflight    PASS, arm now
    armed        done: override on to engage
    engaged      done
    takeoff      done
    lap 1        12.41 s
    course       done
    landed       done: disarm now
    log          saved 0091_auto

No ROS import at the top: tools/ros2/test_quiet_console.py runs it on recorded events.txt lines. Only the console is here: nothing
that flies reads it, and a line it cannot parse is dropped or shown, never raised.
"""
import csv
import json
import logging
import math
import os
import re
import sys
import time

WIDTH = 12                                # the label column
DETECTORS = {"ml_gsc": "ML + GSC", "ml": "ML (no GSC)", "v3": "V3", "v3_gsc": "V3 + GSC", "v1pv2_gsc": "V1pV2 + GSC"}


def row(label, text=""):
    return f"{label:<{WIDTH}} {text}".rstrip()


def emit(text):
    print(text, flush=True)


# ------------------------------------------------------------------------------------------------ the run's facts, before any node starts
def crossings(rows, centre, axis, lateral_m=1.5, min_lap_s=3.0):
    """the times a path ([(t, (n, e, d))]) passes a gate's plane in its through direction (control/lap_timer.hpp, in Python)"""
    out, prev = [], None
    for t, p in rows:
        s = sum(a * (x - c) for a, x, c in zip(axis, p, centre))
        if prev is not None and prev[1] < 0.0 <= s:
            f = -prev[1] / (s - prev[1])
            q = [x0 + f * (x - x0) for x0, x in zip(prev[2], p)]
            tc = prev[0] + f * (t - prev[0])
            if math.dist(q, centre) <= lateral_m and (not out or tc - out[-1] >= min_lap_s):
                out.append(tc)
        prev = (t, s, p)
    return out


def target_laps(bundle):
    """the planned flying laps [s] of the bundle's se3 table, first gate to first gate; [] when it flies none (a hover, half a lap)"""
    try:
        course = bundle["guidance"]["course"]
        gate, table = course["gates"][0], course["se3"]["table"]
        with open(table, encoding="utf-8") as f:
            rows = [(float(r["t"]), tuple(float(r[k]) for k in ("pn", "pe", "pd")))
                    for r in csv.DictReader(line for line in f if not line.startswith("#"))]
        t = crossings(rows, gate["opening_centre_ned"], gate["through_axis_ned"])
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        return []
    return [b - a for a, b in zip(t, t[1:])]


def summary(bundle):
    """the four lines a launch starts with"""
    laps = target_laps(bundle)
    seq = bundle.get("seq") or {}
    tilt = (bundle.get("camera_tilt") or {}).get("planned_deg")
    args = bundle.get("launch_args") or {}
    mode = args.get("detector_mode")
    mode = str((mode[0] if isinstance(mode, (list, tuple)) else mode) or "")
    drone = str(bundle.get("drone") or "?")
    return [row("target lap", " / ".join(f"{x:.2f} s" for x in laps) or "n/a"),
            row("drone", f"{drone}, " + ("dry run (props off)" if seq.get("dry_run") else "PROPS ON")),
            row("camera", "n/a" if tilt is None else f"{float(tilt):g} deg"),
            row("detector", DETECTORS.get(mode, mode or "none"))]


# --------------------------------------------------------------------------------------------------- the nodes' lines, while it runs
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
EVENT = re.compile(r"^\s*\d+\.\d{3} (\S+)(?:\s+(.*))?$")                          # the logger's echo of /seq/events ("%10.3f %-14s ...")
RCL = re.compile(r"^\[(DEBUG|INFO|WARN|ERROR|FATAL)\] \[[\d.]+\] \[([^\]]*)\]: (.*)$")
SAVED = re.compile(r"^run saved: (\S+) \((\d+) records, dropped (\d+)\)")
PHASE = re.compile(r"^(\w+)(?:  \((.*)\))?$", re.S)
BAD = re.compile(r"\b(error|fatal|fail(ed|ure)?|abort(ed)?|exception|terminate called|segmentation fault)\b|what\(\):|Traceback", re.I)
DONE_LAND = (("stop reached", "course"), ("hover complete", "hover"), ("gate transit complete", "course"), ("gate hold complete", "course"))
DOWN = ("touchdown", "throttle demand at idle", "descended past the pad height", "dry run landing timer")
REPEAT_S = 10.0                           # the same warning again (whatever its numbers) within this long is not shown again


class QuietConsole:
    """Turns the processes' output into the console's lines. `feed` takes what a process wrote (launch's ProcessIO events, any chunk);
    `line` one whole line. `out` (tests): where a line goes."""

    def __init__(self, out=emit, clock=time.monotonic):
        self.out, self.clock = out, clock
        self.buffers, self.shown = {}, {}
        self.phase, self.down = "", False

    # ---- the output of a process
    def feed(self, source, data):
        try:
            text = data.decode("utf-8", "replace") if isinstance(data, (bytes, bytearray)) else str(data)
            lines = (self.buffers.pop(source, "") + text).split("\n")
            if lines[-1]:
                self.buffers[source] = lines[-1]
            for x in lines[:-1]:
                self.line(x)
        except Exception as e:            # noqa: BLE001  the console never takes the launch down with it
            self.error(f"console: {e.__class__.__name__}: {e}")

    def line(self, text):
        text = ANSI.sub("", text).rstrip()
        if not text:
            return
        m = EVENT.match(text)
        if m:
            return self.event(m.group(1), m.group(2) or "")
        m = RCL.match(text)
        if m:
            if m.group(1) in ("ERROR", "FATAL"):
                return self.error(m.group(3))
            return self.warning(m.group(3)) if m.group(1) == "WARN" else None
        m = SAVED.match(text)
        if m:
            name = m.group(1).rstrip("/").rsplit("/", 1)[-1]
            return self.say("log", f"saved {name}" + (f" ({m.group(3)} records dropped)" if int(m.group(3)) else ""))
        if BAD.search(text):
            return self.error(text)
        if re.search(r"\bwarning\b", text, re.I):
            return self.warning(text)
        return None

    # ---- one line of the console
    def say(self, label, text=""):
        self.out(row(label, text))

    def error(self, text):
        self._once("ERROR", text, 1.0, text)

    def warning(self, text):
        self._once("WARNING", text, REPEAT_S, re.sub(r"[-+]?\d+(\.\d+)?", "#", text))

    def _once(self, label, text, hold_s, key):
        now = self.clock()
        last = self.shown.get((label, key))
        if last is None or now - last >= hold_s:
            self.shown[label, key] = now
            self.say(label, text)

    # ---- the events of the run (seq/events)
    def event(self, kind, detail):
        bar = detail.strip("# ")
        if kind == "phase":
            self.on_phase(detail)
        elif kind == "lap":
            n, _, t = detail.partition(": ")
            self.say(f"lap {n}", t)
        elif kind == "check":
            if detail.startswith("FAIL "):
                self.say("preflight", "NOT READY: " + detail[5:].split(" -- ")[0])
            elif detail.startswith("WARN "):
                self.warning(detail[5:])
        elif kind == "verdict_at_arm":
            if detail.startswith("FAIL "):
                self.error("armed with a failed check: " + detail[5:])
        elif kind.lower() == "warn":
            if bar:
                self.warning(bar)
        elif kind in ("ERROR", "FAIL", "KILL", "camera_failed"):
            if bar:
                self.error(("KILL: " if kind == "KILL" else "camera: " if kind == "camera_failed" else "") + bar)
        elif kind == "camera_restarted":
            self.say("camera", "restarted")
        elif kind == "course_hold" or (kind == "fence" and "would have landed" in detail):
            self.warning(detail)

    def on_phase(self, detail):
        m = PHASE.match(detail)
        phase, why = (m.group(1), m.group(2) or "") if m else (detail, "")
        before, self.phase = self.phase, phase
        if phase == "PREFLIGHT":
            self.down = False
            if before == "WAIT_ARM":
                self.say("preflight", "checking again: do not arm")
        elif phase == "WAIT_ARM":
            self.down = False
            self.say("preflight", "PASS, arm now")
        elif phase == "ARMED_IDLE":
            self.say("armed", "done: override " + ("off, then on" if "flip it off" in why else "on") + " to engage")
        elif phase == "RAMP":
            self.say("engaged", "done")
        elif phase == "HOVER" and before == "TAKEOFF":
            self.say("takeoff", "done")
        elif phase == "LAND":
            for start, what in DONE_LAND:
                if why.startswith(start):
                    return self.say(what, "done")
            if why.startswith("override back on"):
                self.say("landing", why)
            else:
                self.error("landing: " + (why or "no reason given"))
        elif phase == "SETTLE":
            self.down = why.startswith(DOWN)
            if not self.down:
                self.error(why or "cut to idle, no reason given")
        elif phase == "WAIT_DISARM":
            self.say("landed" if self.down else "stopped", "done: disarm now" if self.down else "disarm now")
        elif phase == "HANDBACK":
            self.say("handback", "override off: the pilot has the sticks")
        elif phase == "MANUAL":
            self.warning("armed before preflight passed: logged, the stack will not engage")
        elif phase == "WAIT_CLOSE" and why == "stop requested":
            self.say("stopped", "stop requested")
        return None


# ------------------------------------------------------------------------------------------------------------- into the launch
class _ErrorsOnly(logging.Filter):
    """on launch's own screen handler: the nodes' lines (logged at INFO) and launch's notes off the screen, its errors on it. The log
    files under ~/.ros/log keep everything"""

    def filter(self, record):
        return record.levelno >= logging.ERROR


_filter = _ErrorsOnly()


def install():
    """the launch's console made quiet: launch prints only its errors, and the returned action (before the nodes' own) hands every
    process's output to a QuietConsole"""
    import launch.logging
    from launch.actions import RegisterEventHandler
    from launch.event_handlers import OnProcessIO
    handler = launch.logging.launch_config.get_screen_handler()
    if _filter not in handler.filters:
        handler.addFilter(_filter)
    console = QuietConsole()

    def take(event):
        console.feed((event.process_name, "err" if event.from_stderr else "out"), event.text)

    return [RegisterEventHandler(OnProcessIO(on_stdout=take, on_stderr=take))]


if __name__ == "__main__":                # a recorded run's console: python quiet_console.py RUN_DIR (bundle.json and events.txt)
    d = sys.argv[1]
    with open(os.path.join(d, "bundle.json"), encoding="utf-8") as fh:
        emit("\n".join(summary(json.load(fh))))
    c = QuietConsole()
    with open(os.path.join(d, "events.txt"), encoding="utf-8", errors="replace") as fh:
        for one in fh:
            c.line(one)
