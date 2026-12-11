#!/usr/bin/env python3
"""Six-side accelerometer calibration modelled on PX4's routine, run on the Jetson.

    ./accel_calibrate.py                      # detects each side by itself; ~8 s per side
    ./accel_calibrate.py --samples 1500       # longer measurement per side
    ./accel_calibrate.py --analyze RUN_DIR    # only the fit, on a session recorded earlier

How it works (PX4 commander/accelerometer_calibration.cpp, in this frame):
  1. It watches the IMU continuously. A side is "still" when the exponential average of
     the acceleration has stopped moving: PX4's test is the peak deviation from a 0.5 s
     EMA staying under 0.75 m/s^2 on every axis for 1.3 s (`--lenient`: 0.5 s). On top
     of PX4, the gyro must agree: its averaged rate and its peak deviation both under
     1 deg/s on every axis, so a drone held in a hand and slowly turning is refused even
     when the accelerometer looks quiet (that happened on the first real session).
  2. Once still, the side is identified from the EMA: the axis within 5 m/s^2 of +-1 g
     while the other two are within 5 m/s^2 of zero. You never say which side you are
     on; you just put the drone on a side that is not done yet. A side already measured
     is announced and skipped, so rotate to another.
  3. On a new side it says "hold still, measuring", collects --samples samples (750 like
     PX4, ~8 s at the link's ~92 Hz) and takes their mean. Motion during the measurement
     restarts that side.
  4. After all six sides: per axis, offset = (side+ + side-) / 2, and a 3x3 matrix T from
     the three +g sides. With row i of A the measured vector (minus offset) when +g was
     on axis i, T = g * inv(A)^T, so that T * (raw - offset) maps every +g side exactly
     onto g on its own axis. The diagonal of T is the inverse scale, the off-diagonals
     are misalignment (PX4 computes the same matrix and keeps only its diagonal as the
     per-axis scale). Both are printed, together with the plain per-axis scale (measured / true;
     the estimator multiplies by its inverse, the `accel_scale` gain printed), and every side after correction as a check (should
     read 1 g on its own axis and zero on the others).

Everything the script reads is recorded, so the session is a normal run directory
`~/flightlogs/NNNN_accel_cal/` with `flight.aigplog` (topics fc_imu and event; the
events mark every side start, done and motion restart), plus `accel_calibration.json`.
`tools/imu_calibrate.py` and `export_aigplog.py` read it like any other run.

Frame (METHOD 3.4): x forward, y left, z up, so level puts +1 g on +z. If the drone lying
level is announced as "upside down", the frame's z sign in METHOD is wrong; the fit is
unaffected (only the side names swap), and that is worth knowing.

Betaflight's own accelerometer zero (`acc_calibration`, the Configurator's "Calibrate
Accelerometer") is subtracted inside the FC before MSP_RAW_IMU is sent, so by default the
script zeroes it first over the CLI (`set acc_calibration = 0,0,0,1`, `save`; the FC
reboots, ~5 s), measures with the sensor's true offsets visible, and restores the original
value at the end, also on Ctrl-C. `--apply-to-fc` instead installs the six-side offsets as
the FC's zero (converted to the sensor's raw units, measured on the spot), which is a
better single-position calibration than the FC's own. `--fc-cal keep` leaves the FC alone
and measures the residual on top of its zero. Every value read or written is in the
session log's events and in accel_calibration.json.

Props off, battery in, FC disarmed, warm the gyro up 5-10 minutes first, and rest the
drone on something rigid for every side. Units: 512 counts per g, 16.4 gyro counts per
deg/s (Betaflight MSP_RAW_IMU).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "msp"))

from msp import MSPError, MSPLink, MSPTimeout  # noqa: E402
from topic_log import AsyncTopicLogger, iter_records  # noqa: E402
import fc_cli  # noqa: E402
import run_dirs  # noqa: E402

ACC_1G = 512.0                 # counts per g
GYRO_LSB_PER_DPS = 16.4        # counts per deg/s
G = 9.80665
MSS_PER_COUNT = G / ACC_1G
AXES = ("x", "y", "z")
IMU_FIELDS = ["seq", "rtt_ms", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "mag_x", "mag_y", "mag_z"]

# PX4 constants, converted from m/s^2 to counts.
EMA_LEN_S = 0.5                                  # EMA time constant
STILL_THR_COUNTS = 0.25 * 3 / MSS_PER_COUNT      # peak deviation from the EMA that still counts as still
MOVING_THR_COUNTS = STILL_THR_COUNTS * 2         # PX4: disp > still_thr2 * 4 (variance) => moving
SIDE_ERR_COUNTS = 5.0 / MSS_PER_COUNT            # tolerance for +-1 g / 0 on each axis
GYRO_STILL_COUNTS = 1.0 * GYRO_LSB_PER_DPS       # gyro EMA and peak deviation must stay under 1 deg/s
STILL_TIME_S, STILL_TIME_LENIENT_S = 1.3, 0.5
DETECT_TIMEOUT_S = 30.0

# Side key -> (axis index, sign of g on it, how to place the drone). +z is level.
SIDES = {
    "zup": (2, +1, "level, the normal way up"),
    "zdown": (2, -1, "upside down"),
    "xup": (0, +1, "nose up, standing on its tail"),
    "xdown": (0, -1, "nose down, standing on its nose"),
    "yup": (1, +1, "left side down (y points left)"),
    "ydown": (1, -1, "right side down"),
}
ORDER = ["zup", "zdown", "xup", "xdown", "yup", "ydown"]


def side_of(ema):
    """PX4 detect_orientation: which side the averaged acceleration says we are on, or None."""
    for key, (axis, sign, _) in SIDES.items():
        if abs(ema[axis] - sign * ACC_1G) < SIDE_ERR_COUNTS and all(
                abs(ema[k]) < SIDE_ERR_COUNTS for k in range(3) if k != axis):
            return key
    return None


def norm(v):
    return math.sqrt(sum(x * x for x in v))


# --------------------------------------------------------------------------------------
# Session: reads the IMU, records everything, runs the PX4 state machine
# --------------------------------------------------------------------------------------
class Session:
    def __init__(self, link, log, echo=print):
        self.link, self.log, self.echo = link, log, echo
        self.seq = 0
        self.ema = None
        self.disp = [0.0, 0.0, 0.0]
        self.gema = None
        self.gdisp = [0.0, 0.0, 0.0]
        self.last_t = None

    def event(self, name, detail=""):
        self.log.publish("event", ["event", "detail"], [name, detail])
        self.echo(f"  [{time.monotonic():.3f}] {name} {detail}".rstrip())

    def sample(self):
        """One MSP_RAW_IMU exchange, recorded; updates the EMA and displacement."""
        t_sent = time.monotonic()
        acc, gyro, mag = self.link.raw_imu()
        t = time.monotonic()
        self.seq += 1
        self.log.publish("fc_imu", IMU_FIELDS, [self.seq, (t - t_sent) * 1e3, *acc, *gyro, *mag], timestamp_ns=round(t * 1e9))
        if self.ema is None:
            self.ema, self.gema, self.last_t = [float(v) for v in acc], [float(v) for v in gyro], t
        else:
            dt = max(1e-3, t - self.last_t)
            w = min(1.0, dt / EMA_LEN_S)
            self.last_t = t
            for i in range(3):
                self.ema[i] = self.ema[i] * (1 - w) + acc[i] * w
                d = abs(acc[i] - self.ema[i])
                # PX4: the displacement decays, and jumps up to any larger deviation.
                self.disp[i] = max(self.disp[i] * (1 - w), d)
                self.gema[i] = self.gema[i] * (1 - w) + gyro[i] * w
                self.gdisp[i] = max(self.gdisp[i] * (1 - w), abs(gyro[i] - self.gema[i]))
        return acc, gyro, t

    @property
    def still(self):
        return (max(self.disp) < STILL_THR_COUNTS and max(self.gdisp) < GYRO_STILL_COUNTS
                and max(abs(v) for v in self.gema) < GYRO_STILL_COUNTS)

    @property
    def moving(self):
        return (max(self.disp) > MOVING_THR_COUNTS or max(self.gdisp) > 2 * GYRO_STILL_COUNTS
                or max(abs(v) for v in self.gema) > 2 * GYRO_STILL_COUNTS)

    def why_not_still(self):
        parts = []
        if max(self.disp) >= STILL_THR_COUNTS:
            parts.append(f"acc peak deviation {max(self.disp):.0f} counts (limit {STILL_THR_COUNTS:.0f})")
        if max(self.gdisp) >= GYRO_STILL_COUNTS:
            parts.append(f"gyro jitter {max(self.gdisp) / GYRO_LSB_PER_DPS:.2f} deg/s (limit 1)")
        if max(abs(v) for v in self.gema) >= GYRO_STILL_COUNTS:
            parts.append(f"turning at {max(abs(v) for v in self.gema) / GYRO_LSB_PER_DPS:.2f} deg/s (limit 1): put it down")
        return "; ".join(parts) or "still"

    def wait_still(self, still_time):
        """PX4 detect_orientation's loop: returns the side key once still, or None on timeout."""
        t0 = time.monotonic()
        still_since = None
        last_report = 0.0
        while time.monotonic() - t0 < DETECT_TIMEOUT_S:
            try:
                self.sample()
            except (MSPTimeout, MSPError):
                continue
            now = time.monotonic()
            if self.still:
                if still_since is None:
                    still_since = now
                elif now - still_since >= still_time:
                    return side_of(self.ema)
            elif self.moving:
                still_since = None
            if now - last_report > 5.0:
                last_report = now
                self.echo(f"  waiting for the drone to be still: acc EMA {[round(v) for v in self.ema]} counts; "
                          + self.why_not_still())
        return None

    def measure(self, key, n_samples):
        """PX4 accel_calibration_worker: mean of n samples; motion restarts the side."""
        acc_sum, gyro_sum, n, t_start = [0.0] * 3, [0.0] * 3, 0, time.monotonic()
        while n < n_samples:
            try:
                acc, gyro, _ = self.sample()
            except (MSPTimeout, MSPError):
                continue
            if self.moving:
                return None, time.monotonic() - t_start
            for i in range(3):
                acc_sum[i] += acc[i]; gyro_sum[i] += gyro[i]
            n += 1
        return {"acc_mean_counts": [round(v / n, 3) for v in acc_sum],
                "gyro_mean_dps": [round(v / n / GYRO_LSB_PER_DPS, 4) for v in gyro_sum],
                "samples": n, "duration_s": round(time.monotonic() - t_start, 2)}, None


def run_session(link, log, wanted, n_samples, still_time, echo=print):
    done = {}
    echo(f"Sides to measure: {' '.join(wanted)}. Put the drone on any of them and hold it still.")
    log.publish("event", ["event", "detail"], ["calibration_started", f"sides {' '.join(wanted)}, {n_samples} samples per side"])
    s = Session(link, log, echo)
    while len(done) < len(wanted):
        pending = [k for k in wanted if k not in done]
        echo(f"\nPending: {' '.join(pending)}")
        key = s.wait_still(still_time)
        if key is None:
            echo("  not still for long enough within 30 s, or no side recognised "
                 f"(acc EMA {[round(v) for v in (s.ema or [0, 0, 0])]} counts). Rest it on a rigid surface and try again.")
            continue
        if key in done or key not in wanted:
            why = "is already done" if key in done else "is not in the requested set"
            echo(f"  {key} ({SIDES[key][2]}) {why}; rotate to one of: {' '.join(pending)}")
            # Wait until it actually moves off this side before looking again.
            t_wait = time.monotonic()
            while side_of(s.ema) == key:
                try:
                    s.sample()
                except (MSPTimeout, MSPError):
                    pass
                if time.monotonic() - t_wait > 10.0:
                    t_wait = time.monotonic()
                    echo(f"  still on {key}; pending: {' '.join(pending)}")
            continue
        echo(f"  detected {key}: {SIDES[key][2]}. Hold still, measuring {n_samples} samples...")
        s.event("side_start", key)
        result, moved_after = s.measure(key, n_samples)
        if result is None:
            s.event("side_motion", f"{key}: moved after {moved_after:.1f} s, restarting this side")
            echo("  detected motion, hold still. Measuring this side again.")
            continue
        done[key] = result
        s.event("side_done", f"{key}: acc mean {result['acc_mean_counts']} counts over {result['samples']} samples")
        echo(f"  {key} done: acc {[round(v) for v in result['acc_mean_counts']]} counts, "
             f"|a| {norm(result['acc_mean_counts']) / ACC_1G:.4f} g. "
             + (f"Rotate to a different side: {' '.join(k for k in wanted if k not in done)}" if len(done) < len(wanted) else "All sides done."))
    log.publish("event", ["event", "detail"], ["calibration_done", " ".join(done)])
    return done


# --------------------------------------------------------------------------------------
# Fit, as PX4 calculate_calibration_values
# --------------------------------------------------------------------------------------
def inv3(m):
    a, b, c = m[0]; d, e, f = m[1]; g, h, i = m[2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-9:
        raise ValueError("singular side matrix")
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def matvec(m, v):
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def fit(sides):
    """sides: {key: {'acc_mean_counts': [...]}}. Returns offsets, T matrix, scales, checks."""
    res = {"offset_counts": [None] * 3, "offset_mss": [None] * 3, "scale": [None] * 3, "notes": []}
    for i, ax in enumerate(AXES):
        up, dn = sides.get(f"{ax}up"), sides.get(f"{ax}down")
        if up and dn:
            a_up, a_dn = up["acc_mean_counts"][i], dn["acc_mean_counts"][i]
            res["offset_counts"][i] = round((a_up + a_dn) / 2, 3)
            res["offset_mss"][i] = round((a_up + a_dn) / 2 * MSS_PER_COUNT, 4)
            res["scale"][i] = round((a_up - a_dn) / (2 * ACC_1G), 5)
        else:
            res["notes"].append(f"axis {ax}: missing {'both sides' if not (up or dn) else 'the down side' if up else 'the up side'}")
    if all(v is not None for v in res["offset_counts"]) and all(f"{ax}up" in sides for ax in AXES):
        off = res["offset_counts"]
        A = [[sides[f"{ax}up"]["acc_mean_counts"][j] - off[j] for j in range(3)] for ax in AXES]
        try:
            A_inv = inv3(A)
            # Rows of A are measurements, so the matrix that sends measurement i to
            # g * e_i is g * inv(A) transposed. T is dimensionless: counts -> counts.
            T = [[A_inv[j][i] * ACC_1G for j in range(3)] for i in range(3)]
            res["T"] = [[round(v, 6) for v in row] for row in T]
            res["misalignment_deg"] = {
                f"{AXES[i]}{AXES[j]}": round(math.degrees(math.atan(T[i][j] / T[i][i])), 3)
                for i in range(3) for j in range(3) if i != j}
            checks = {}
            for key, s in sides.items():
                c = matvec(T, [s["acc_mean_counts"][k] - off[k] for k in range(3)])
                checks[key] = {"corrected_counts": [round(v, 2) for v in c], "norm_g": round(norm(c) / ACC_1G, 5)}
            res["checks"] = checks
        except ValueError as exc:
            res["notes"].append(str(exc))
    return res


def report(sides, res, out_path):
    print("\nSides")
    print(f"{'side':6} {'placement':34} {'n':>5} {'s':>6} {'acc mean counts':>24} {'|a| g':>8} {'gyro mean deg/s':>26}")
    for key in ORDER:
        s = sides.get(key)
        if s is None:
            print(f"{key:6} {SIDES[key][2]:34} {'-':>5}"); continue
        print(f"{key:6} {SIDES[key][2]:34} {s['samples']:5d} {s['duration_s']:6.1f} {str([round(v) for v in s['acc_mean_counts']]):>24} "
              f"{norm(s['acc_mean_counts']) / ACC_1G:8.4f} {str(s['gyro_mean_dps']):>26}")
    print("\nAccelerometer (512 counts = 1 g)")
    for i, ax in enumerate(AXES):
        if res["offset_counts"][i] is None:
            continue
        print(f"  {ax}: offset {res['offset_counts'][i]:+8.2f} counts = {res['offset_mss'][i]:+.4f} m/s^2   scale {res['scale'][i]:.5f}")
    if all(v is not None for v in res["scale"]):
        print("  autonomy.yaml accel_scale (1 / scale, the gain the filter multiplies by): ["
              + ", ".join(f"{1.0 / v:.5f}" for v in res["scale"]) + "]")
    if "T" in res:
        print("  PX4-style transform T (corrected = T * (raw - offset)):")
        for row in res["T"]:
            print("    [" + "  ".join(f"{v:+.5f}" for v in row) + "]")
        mis = res["misalignment_deg"]
        print("  misalignment (deg): " + ", ".join(f"{k} {v:+.2f}" for k, v in mis.items()))
        print("  check, every side after correction (should read 1.0000 g):")
        for key in ORDER:
            if key in res["checks"]:
                c = res["checks"][key]
                print(f"    {key:6} {c['norm_g']:.4f} g   {c['corrected_counts']}")
    for n in res["notes"]:
        print("  note:", n)
    gyros = [s["gyro_mean_dps"] for s in sides.values()]
    if gyros:
        gm = [statistics.fmean(g[i] for g in gyros) for i in range(3)]
        print(f"\nGyro offset over all sides (deg/s): {[round(v, 3) for v in gm]}")
        res["gyro_offset_dps"] = [round(v, 4) for v in gm]
    with open(out_path, "w") as fh:
        json.dump({"frame": "x forward, y left, z up (METHOD 3.4)", "acc_1g": ACC_1G, "gyro_counts_per_dps": GYRO_LSB_PER_DPS,
                   "sides": sides, "fit": res}, fh, indent=2)
    print(f"\nwrote {out_path}")


# --------------------------------------------------------------------------------------
def sides_from_log(run_dir):
    """Rebuild the per-side means from a session's flight.aigplog (side_start .. side_done)."""
    path = os.path.join(run_dir, "flight.aigplog")
    events, imu = [], []
    for r in iter_records(path, on_truncated="stop"):
        if r["type"] != "data":
            continue
        v = dict(zip(r["fields"], r["values"]))
        if r["topic"] == "event":
            events.append((r["timestamp_ns"], v["event"], v["detail"]))
        elif r["topic"] == "fc_imu":
            imu.append((r["timestamp_ns"], [v["acc_x"], v["acc_y"], v["acc_z"]], [v["gyro_x"], v["gyro_y"], v["gyro_z"]]))
    sides = {}
    start = None
    for ts, ev, detail in events:
        if ev == "side_start":
            start = (ts, detail)
        elif ev == "side_done" and start:
            key = detail.split(":")[0]
            rows = [(a, g) for t, a, g in imu if start[0] <= t <= ts]
            if rows:
                sides[key] = {"acc_mean_counts": [round(statistics.fmean(a[i] for a, _ in rows), 3) for i in range(3)],
                              "gyro_mean_dps": [round(statistics.fmean(g[i] for _, g in rows) / GYRO_LSB_PER_DPS, 4) for i in range(3)],
                              "samples": len(rows), "duration_s": round((ts - start[0]) / 1e9, 2)}
            start = None
    return sides


# --------------------------------------------------------------------------------------
# Betaflight's own accelerometer zero
# --------------------------------------------------------------------------------------
def fc_read_acc_zero(port, baud):
    """[x, y, z, calibrated] in the sensor's raw units; the FC reboots on the way out."""
    v = fc_cli.read_setting(port, baud, "acc_calibration")
    if not (isinstance(v, list) and len(v) == 4):
        raise fc_cli.CliError(f"unexpected acc_calibration value {v!r}")
    return v


def fc_write_acc_zero(port, baud, values, echo=print):
    echo(f"  FC: set acc_calibration = {','.join(str(v) for v in values)}, save, reboot...")
    fc_cli.write_settings(port, baud, {"acc_calibration": list(values)})
    echo("  FC back on MSP.")


def measure_level_mean(port, baud, seconds=2.0):
    """Mean MSP_RAW_IMU accel over a couple of seconds (for the raw-unit probe)."""
    link = MSPLink(port, baud, timeout=0.3).open()
    try:
        acc_sum, n, t0 = [0.0] * 3, 0, time.monotonic()
        while time.monotonic() - t0 < seconds:
            try:
                a, _, _ = link.raw_imu()
            except (MSPTimeout, MSPError):
                continue
            for i in range(3):
                acc_sum[i] += a[i]
            n += 1
        return [v / max(n, 1) for v in acc_sum]
    finally:
        link.close()


def fc_raw_units_per_count(port, baud, echo=print, probe=1024):
    """How many of the FC's raw accelerometer units make one MSP count (8 for a 4096
    LSB/g sensor): set a known z zero, watch the MSP reading move, put zero back."""
    before = measure_level_mean(port, baud)
    fc_write_acc_zero(port, baud, [0, 0, probe, 1], echo)
    after = measure_level_mean(port, baud)
    fc_write_acc_zero(port, baud, [0, 0, 0, 1], echo)
    delta = before[2] - after[2]
    if delta <= 0:
        raise fc_cli.CliError(f"probe did not move the z reading as expected ({before[2]:.1f} -> {after[2]:.1f})")
    ratio = probe / delta
    echo(f"  FC raw units per MSP count: {ratio:.3f} (z moved {delta:.1f} counts for a {probe} raw zero)")
    return ratio


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyTHS1")
    ap.add_argument("--baud", type=int, default=460800)
    ap.add_argument("--samples", type=int, default=750, help="samples per side (PX4: 750; ~8 s here)")
    ap.add_argument("--lenient", action="store_true", help="0.5 s of stillness instead of 1.3 s before a side counts")
    ap.add_argument("--sides", nargs="*", choices=ORDER, help="only these sides (default all six)")
    ap.add_argument("--out", default=os.path.expanduser("~/flightlogs"), help="run directory root")
    ap.add_argument("--analyze", metavar="RUN_DIR", help="skip recording; refit a session directory")
    ap.add_argument("--fc-cal", choices=["zero", "keep"], default="zero",
                    help="zero: clear Betaflight's acc_calibration for the measurement and restore it after "
                         "(default); keep: measure on top of whatever the FC has")
    ap.add_argument("--apply-to-fc", action="store_true",
                    help="at the end, install the measured offsets as Betaflight's acc_calibration "
                         "instead of restoring the old value (saved to EEPROM)")
    a = ap.parse_args(argv)

    if a.analyze:
        sides = sides_from_log(a.analyze.rstrip("/"))
        if not sides:
            raise SystemExit(f"{a.analyze}: no completed sides in its log")
        report(sides, fit(sides), os.path.join(a.analyze, "accel_calibration.json"))
        return 0

    wanted = a.sides or ORDER
    fc_zero_before = fc_zero_during = fc_zero_after = None
    if a.fc_cal == "zero" or a.apply_to_fc:
        fc_zero_before = fc_read_acc_zero(a.port, a.baud)
        print(f"FC acc_calibration before: {fc_zero_before} (raw units; 4th = calibrated flag)")
        if a.fc_cal == "zero":
            if fc_zero_before[:3] != [0, 0, 0]:
                fc_write_acc_zero(a.port, a.baud, [0, 0, 0, 1])
            fc_zero_during = [0, 0, 0, 1]
        else:
            fc_zero_during = list(fc_zero_before)
    run_dir = run_dirs.make_run_dir(a.out, "accel_cal")
    log = AsyncTopicLogger(os.path.join(run_dir, "flight.aigplog"))
    link = MSPLink(a.port, a.baud, timeout=0.3).open()
    try:
        if link.status()["armed"]:
            raise SystemExit("the FC reports ARMED; disarm first")
        print(f"FC: {link.fc_variant()} {link.fc_version()}, disarmed. Recording to {run_dir}")
        print("Props OFF. Rest the drone on something rigid for every side; do not touch it while a side is measured.")
        log.publish("run_metadata", ["json"], [json.dumps({
            "producer": "accel_calibrate.py", "fc": f"{link.fc_variant()} {link.fc_version()}", "port": a.port,
            "samples_per_side": a.samples, "still_time_s": STILL_TIME_LENIENT_S if a.lenient else STILL_TIME_S,
            "frame": "x forward, y left, z up", "acc_1g": ACC_1G, "gyro_counts_per_dps": GYRO_LSB_PER_DPS,
            "fc_acc_calibration_before": fc_zero_before, "fc_acc_calibration_during": fc_zero_during})])
        if fc_zero_during is not None:
            log.publish("event", ["event", "detail"], ["fc_acc_calibration",
                        f"before {fc_zero_before}, during measurement {fc_zero_during}"])
        try:
            sides = run_session(link, log, wanted, a.samples, STILL_TIME_LENIENT_S if a.lenient else STILL_TIME_S)
        except KeyboardInterrupt:
            print("\naborted; fitting what was measured")
            sides = None
    finally:
        link.close()
        stats = log.close()
    if sides is None:
        sides = sides_from_log(run_dir)
    result = fit(sides) if sides else None

    # Put the FC's zero back, or install ours. Always, so the FC never stays zeroed.
    fc_note = None
    if fc_zero_before is not None:
        try:
            if a.apply_to_fc and result and all(v is not None for v in result["offset_counts"]):
                ratio = fc_raw_units_per_count(a.port, a.baud)
                ours = [int(round(c * ratio)) for c in result["offset_counts"]] + [1]
                fc_write_acc_zero(a.port, a.baud, ours)
                fc_zero_after = ours
                fc_note = f"installed the six-side offsets as the FC's acc_calibration: {ours} (raw units, {ratio:.3f} per count)"
            elif fc_zero_during != list(fc_zero_before):
                fc_write_acc_zero(a.port, a.baud, fc_zero_before)
                fc_zero_after = list(fc_zero_before)
                fc_note = f"restored the FC's acc_calibration to {fc_zero_before}"
            else:
                fc_zero_after = list(fc_zero_before)
                fc_note = f"FC's acc_calibration left as it was: {fc_zero_before}"
        except Exception as exc:
            fc_note = (f"COULD NOT write the FC's acc_calibration ({type(exc).__name__}: {exc}); it is probably still "
                       f"{fc_zero_during}. Restore by hand in the CLI: set acc_calibration = "
                       f"{','.join(str(v) for v in fc_zero_before)} then save")
        print("\n" + fc_note)
    if not sides:
        print("no side completed"); return 1
    result["fc_acc_calibration"] = {"before": fc_zero_before, "during": fc_zero_during, "after": fc_zero_after, "note": fc_note}
    report(sides, result, os.path.join(run_dir, "accel_calibration.json"))
    print(f"session log: {run_dir}/flight.aigplog ({stats['written_records']} records, {sum(stats['dropped_records'].values())} dropped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
