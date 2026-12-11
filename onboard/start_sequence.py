#!/usr/bin/env python3
# KEPT ONLY AS A TEST REFERENCE (2026-12-08), NOT A FLIGHT LAUNCHER: onboard/test_seq_native.py and the three tests that import it fly this file against the C++ sequencer. Flights run the ROS 2 graph (drone.launch.py).
"""Start sequence for autonomous flight: METHOD.md section 7.2, through the hover.

The pilot is in full control of arming and of manual vs offboard. This file never
raises ARM and owns no switch: it waits for the pilot to arm on the transmitter, and
the pilot's MSP OVERRIDE switch is the "go". No laptop is needed at flight time: on
the drone it runs from boot as aigp-autonomy.service (autofly.sh), flight after flight.

    python3 onboard/start_sequence.py --fake --dry-run                   # laptop: scripted pilot, no link
    python3 onboard/start_sequence.py --fake --fake-pilot handback       # laptop: the pilot takes over mid-hover
    ~/target/start_sequence.py --dry-run                                 # board, props off, foreground
    ~/target/start_sequence.py --service                                 # what the boot service runs
    python3 onboard/start_sequence.py --fake --law hover --fc-mode acro  # rates commanded (hover_controller.py)
    python3 onboard/start_sequence.py --fake --law hover --fc-mode acro --circle-radius 1 --circle-speed 0.5
                                                                         # ... then one slow circle, then land
    python3 onboard/start_sequence.py --fake --law hover --fc-mode acro --gate-hold-m 5 --gate-source fake
                                                                         # ... then hold 5 m in front of a gate on the PnP
    ~/target/start_sequence.py --gate-source camera --hover-throttle 0.38
                                                                         # board, MODE 1: throttle only (mask 4), the pilot
                                                                         # on the sticks; the ESKF corrected by the gate's PnP
    ~/target/start_sequence.py --law hover --fc-mode angle --override-mask 15 --gate-hold-m 5 --gate-source camera \
                               --hover-throttle 0.38                     # board, MODE 2: all four sticks in ANGLE, hold 5 m
                                                                         # in front of the gate, nose on it, on the same ESKF
    ~/target/start_sequence.py --bench --law hover --fc-mode angle --override-mask 15 --gate-hold-m 5 --gate-source camera
                                                                         # board, props off, NO pilot: the same chain with the
                                                                         # FC never armed, logged as NNNN_bench (bench-drone.sh)
    ~/target/start_sequence.py --law level --fc-mode angle --override-mask 15 --gate-source camera --gate-range-m 2.5 \
                               --gate-latch-partial --hover-alt 1.35 --control p
                                                                         # board, the PAD 2.5 m FROM THE GATE, mode 1: level
                                                                         # sticks and zero yaw from here, throttle on the gate's
                                                                         # height (the latch on the partial fit, METHOD 6.6 item 4)
    ~/target/start_sequence.py --law hover --fc-mode angle --override-mask 15 --gate-source camera --gate-range-m 2.5 \
                               --gate-latch-partial --gate-hold-m 2.5 --control p
                                                                         # ... mode 2 from the same pad: the hold 2.5 m out on
                                                                         # the opening fit
    ~/target/start_sequence.py --law hover --fc-mode angle --override-mask 15 --gate-source camera --gate-range-m 4.5 \
                               --gate-latch-partial --hover-alt 2 --circle-radius 2 --circle-centre back \
                               --fence-up 3 --fence-xy 8 --max-flight-s 90 --control pd
                                                                         # board, THE CIRCLE: up to 2 m over the pad 4.5 m in
                                                                         # front of the gate, one 4 m-diameter lap behind the
                                                                         # pad at 0.5 m/s with the gate in frame throughout
                                                                         # (the position from its PnP), hover, land

Phases (each an `event` record; every control tick a `cmd` record):

    BOOT_ARMED   the FC was already armed when the process started (a restart
                 mid-flight): send nothing, wait for the pilot to disarm
    PREFLIGHT    disarmed, nothing sent: the ready verdict (START_SEQUENCE.md
                 section 2), re-evaluated until every hard check passes
    MANUAL       the pilot armed before the verdict passed: logged as a manual
                 flight, never engaged
    WAIT_ARM     ready: the idle frame streams (throttle minimum); the pilot arms.
                 Moving the drone or a failing re-check goes back to PREFLIGHT.
                 --bench: engages HERE, at once, without the pilot -- the FC stays
                 disarmed, ARM is never sent, the throttle is pinned at idle -- so
                 the chain camera -> PnP -> anchor -> hover law -> sticks runs and
                 is logged (gate, anchor, gatehold, hover, cmd) as NNNN_bench/
    WATCH        --watch S: no pilot, no arm, no law. From WAIT_ARM the whole stack
                 runs S seconds -- the camera, the detector, the anchor or the map
                 fusion, the ESKF at the flight's poll rates, the idle RC frame --
                 and is logged as NNNN_watch/; then the run closes and the session
                 ends. For validating gate detection with the drone held or carried
                 (GATE_WATCH_TEST.md; the report: onboard/gate_watch_report.py)
    ARMED_IDLE   armed at idle; engages on a rising edge of the pilot's override
                 switch, held --engage-hold-s, with the FC echoing the MSP sticks,
                 still on the pad
    RAMP         throttle ramps from idle to liftoff
    TAKEOFF      altitude loop: the reference rises to --hover-alt at --climb-mps
    HOVER        hold at --hover-alt for --hover-s, released only when still
    COURSE       --law course: the PQ1 spline from the hover point (geo_tracker on
                 course_path: a hover approach joined onto the untouched race path),
                 two laps at --course-cruise, stopping at the end or
                 --course-stop-after-gate; then LAND from there
    CIRCLE       --law hover with --circle-radius: one slow horizontal circle from
                 the hover point, then HOVER again. --circle-mode follow (default)
                 is hover_controller.CircleFollower: the reference is the drone's own
                 projection onto the circle and the speed profile advances with its
                 progress; `track` is CircleReference, a clock-driven reference.
                 --circle-centre puts the centre right/left/back/front of the nose
                 (default: the side of the turn). On a --gate-source the lap is
                 checked against the camera's field from the latched gate before it
                 is flown (circle_gate_view; nominally again at parse time) and
                 refused -- LAND from the hover -- if the gate would leave the frame
                 or the detector's range window, which the lap widens for itself
    GATE_HOLD    --law hover with --gate-hold-m: hold that distance in front of the
                 gate in view, nose at it, on the PnP (gate_hold.py, METHOD 6.6).
                 ACQUIRE holds the hover point while the first sightings latch the
                 gate as a landmark, APPROACH slews the reference to the hold
                 point, HOLD stays --gate-hold-s, then LAND. Sightings come from
                 --gate-source: `camera` (the board's camera through CameraCapture's
                 raw-frame tap and gate_hold.GateMeasurement, in its own thread) or
                 `fake` (a gate 5 m ahead, seen from the estimate) on the laptop and
                 for dry runs. With any --gate-source the gate is latched as a
                 landmark from ENGAGE ON THE PAD and every sighting is fused into the
                 ESKF from then on (GateAnchor), whatever the law: --gate-source alone
                 is MODE 1, the level law's throttle on a gate-corrected ESKF.
                 With --gate-transit-m the hold is followed, once it has held
                 --gate-hold-s and settled (--gate-settle-*), by the sub-phases
                 TRANSIT (straight through the opening to --gate-transit-m behind
                 it, at --gate-transit-mps), TURN (--gate-turn-deg in place at
                 --gate-turn-dps; 180 faces the gate's back) and REHOVER (at
                 --gate-rehover-behind-m / --gate-rehover-right-m from the opening,
                 as the transit looks; held --gate-rehover-s), then LAND. The gate is
                 out of frame from just before the opening until the turn is done:
                 the anchor dead-reckons for the plan's nominal time plus
                 --gate-blind-margin-s, and lands if it has not seen the gate again
                 by then (gate_hold.GateHold.begin_transit)
    LAND         reference descends at --descent-mps until touchdown
    WAIT_DISARM  throttle minimum until the pilot disarms
    HANDBACK     the pilot flipped override off: nothing more is sent this flight
    WAIT_CLOSE   disarmed: the run is closed --stop-delay-s later

This file flies the hover and lands, and with `--law course` the PQ1 course
between them (flight_client/geo_tracker.py, the geometric tracker, through the
same plant layer as the hover law).

Logging. Like `sysid_logger.py --armed-only`: nothing is written while disarmed;
the last --preroll-s of records (and video) are kept in memory, and at the arm a
run directory `~/flightlogs/NNNN_auto/` (`_manual` for a manual flight)
is opened with that pre-roll, the preflight verdict and the flight, and closed
--stop-delay-s after the disarm: flight.aigplog, events.txt, meta.json and
camera.mkv. One process owns the MSP port and the camera, so this replaces the
logger service while installed.

Control. The FC is in ANGLE mode by default (`--fc-mode angle`): level sticks
ARE level, Betaflight's own attitude loop holds it, and this file only closes
the altitude loop -- throttle = hover + Kp*(z_ref - z) + Kd*(vz_ref - vz).
`--fc-mode acro` closes a P attitude loop on the estimator's roll/pitch and
sends body rates through the FC's rate profile; it is the mode the course
controller will use, and the stick signs it needs are bench inputs
(`--stick-signs`). `--law hover` (ACRO only) replaces the airborne law with
hover_controller.py's cascade: position -> attitude -> damped, acceleration-
bounded body rates, and a yaw hold; `--hover-alt 1.5` is its target. Altitude: the level law (the first,
throttle-only hover) flies on the FC barometer through BaroFilter, zeroed at the arm
and at engage; `--law hover` and `--law course` read the ESKF for all three axes and
only log the barometer (decision 2026-09-16). `--alt-source eskf` puts the level law
on the ESKF too, and any `--gate-source` does so unconditionally: the barometer is
never in the loop when the gate is (decision 2026-09-16, evening). `--gate-hold-m`
drives the hover cascade from gate_hold.py: the gate seen by the camera is latched as
a landmark, every later sighting is fused into the ESKF at its capture time, and the
reference is the hold point in front of it. `--law hover --fc-mode angle` sends the
cascade's attitude REFERENCE as ANGLE-mode sticks (tilt = stick x --level-limit-deg,
Betaflight's own attitude loop underneath) instead of body rates: the mode the gate
hold flies first, needing no rate-loop tuning.

Safety. The pilot's ARM switch is the kill and the override switch hands the
sticks back, at every moment. `msp_override_channels_mask` must be 15 (the four
sticks, never ARM or the override switch), checked against the newest saved FC
dump, `fc_config/<drone>/*/dump_all.txt` (`--mask-check dump`). `--mask-check cli`
reads the live FC instead, but leaving the CLI reboots the FC, and on Bilbo a
CLI reboot leaves the FC silent on the UART until a power cycle (2026-09-16), so
it is never the boot default. Re-dump after every FC config change. Nothing is sent
until the verdict passes, so the override switch does nothing while the Jetson
is not ready -- IF Betaflight lapses a silent MSP override back to the radio,
which is still to be verified on the bench (TODO 3, "Staleness"). Watchdogs
while engaged: tilt, telemetry stall, link loss, pilot disarm, override off,
battery, flight time, NaN or runaway estimate, geofence, position uncertainty;
a stall guard streams a level, descending frame if the control loop stops.

Settings. `autonomy.yaml` beside this file: `defaults:` then `drones.<name>:`
(the name from ~/.drone_name), keys are this file's long options with `_`;
command-line flags win.

Units and frames (METHOD 3.4): accelerometer 512 counts per g; gyro 16.4 counts
per deg/s; the FC board is x forward, y left, z up, so `--imu-axes x,-y,-z`
maps it to the estimator's forward-right-down. Spawn yaw is 0: the nose is
placed along gate 1's through-axis (world north). MSP_SET_RAW_RC is in receiver
channel order (AETR with `map AETR1234`); MSP_RC reads back in Betaflight's
function order (roll, pitch, yaw, throttle, aux).
"""
import argparse
import collections
import hashlib
import json
import math
import os
import select
import shutil
import signal
import struct
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from aigp.estimate import Estimator as _AigpEstimator  # noqa: E402
from aigp.control import Controller                    # noqa: E402
from aigp.types import Command                         # noqa: E402

import params                          # noqa: E402  (VIS_OBSERVE_BUDGET_MS 25 is params.yaml's default since 2026-09-24; this entry point used to set it)

from seqlib.consts import (  # noqa: E402,F401  (moved 2026-09-20)
    mspmod, MSPLink, MSPError, MSPTimeout, MSP_STATUS, MSP_RAW_IMU, MSP_ATTITUDE, MSP_ALTITUDE,
    MSP_ANALOG, MSP_RC, MSP_RC_TUNING, SENSOR_BARO, decode_arming_flags, RCTransmitter, RC_MIN,
    RC_MID, AUX_LOW, AUX_HIGH, IDX_ROLL, IDX_PITCH, IDX_THROTTLE, IDX_YAW, IDX_AUX1,
    AsyncTopicLogger, G, ACC_1G, GYRO_PER_DPS, PAD_UPDATE_MIN_DT, DEFAULT_PORT, DEFAULT_CONFIG,
    STATE_FILE, ENGAGED, AIRBORNE, STREAMING, FN_ROLL, FN_PITCH, FN_YAW, FN_THROTTLE, FN_AUX1,
    FN_TO_RAW, MODE_ARM, MODE_ANGLE, MODE_MSP_OVERRIDE, MASK_THROTTLE, MASK_WANTED, STICKS_RAW,
    GATE_RING_HALF_M, GATE_OPENING_HALF_M, GATE_CENTRE_ABOVE_FLOOR_M, PAD_SQUARE_MIN_M)
# mono() moved to seqlib/clock.py (2026-09-20) so the modules broken out of
# this file share one clock; re-exported here, where every call site expects it.
from seqlib.clock import mono          # noqa: E402,F401
from seqlib.map_noise import map_gates, map_kwargs, map_noise, pose_cov_noise_path, worker_rows  # noqa: E402,F401
from gate_net import NETDET_FIELDS     # noqa: E402  (numpy + params at import; the model is the worker's)

# --walk: one record per sighting. u/v 0-7 are gate_corners_v2's eight slots (0-3 the inner opening TL,TR,BR,BL, then 4-7 the
# outer border), vis 0-7 their confidence, c0u..c3v the classical 4-corner square; all in the detector's working pixels, distorted
WALK_SIGHT_FIELDS = (("t_cap", "frame", "det", "method", "trusted", "px", "py", "pz", "nx", "ny", "nz", "reproj_px", "area_px", "opening_center")
                     + tuple(f"{a}{i}" for i in range(8) for a in "uv") + tuple(f"vis{i}" for i in range(8))
                     + tuple(f"c{i}{a}" for i in range(4) for a in "uv"))
NETDET_RECENT = 60                     # the netdet records PREFLIGHT's `learned pad smoke` reads (~2 s)


from seqlib.link import NativePoller, Poller, angle_with_override, check_override_config, FcDumpError, resolve_fc_dump, parse_aux, read_dump_config, read_override_config  # noqa: E402,F401  (moved 2026-09-20)
from seqlib.link import fc_throttle_path  # noqa: E402  (--course-law ohio's throttle_curve, 2026-10-14)










from seqlib.geometry import ImuAxes, camera_field, circle_gate_view, course_fence_box, gate_range_window, make_circle  # noqa: E402,F401  (moved 2026-09-20)












from seqlib.fakes import FakeGateSource, FakeLink, FakeMapGateSource, FakePilot  # noqa: E402,F401  (moved 2026-09-20)
from seqlib.link import _parse_analog, _parse_status  # noqa: E402,F401












from seqlib.sources import CameraGateSource  # noqa: E402,F401  (moved 2026-09-20)




# ============================================================ estimator =====
class Estimator(_AigpEstimator):
    """The board's estimator: the filter plus the thread, the lock and the units.

    Implements aigp.estimate.Estimator, so a missing method is a TypeError at
    construction -- which on the board is PREFLIGHT, not mid-phase.

    The filter itself (eskf15.PythonESKF15 or eskf15.NativeESKF15) is owned, not
    inherited: the ABC cannot sit on the C++ class's MRO without a metaclass
    conflict with pybind11_type.
    """

    def __init__(self, axes, spawn_yaw_rad, log, accel_scale=None, sigma_wb0=None):
        import eskf15
        # Per-drone calibration, measured and until now applied nowhere that flies
        # (calibration/<drone>/README.md). The accel offsets already live on the FC as
        # acc_calibration, so MSP_RAW_IMU arrives offset-corrected; the scale does not.
        # Both are module globals that reset() reads, so they go on before the filter is
        # built rather than onto the instance after: a later reset() drops an instance value.
        if accel_scale is not None:
            eskf15.ACCEL_SCALE = np.asarray(accel_scale, float)
        if sigma_wb0 is not None:
            eskf15.SIGMA_WB0 = float(sigma_wb0)
        self.m = eskf15
        self.axes = axes
        self.e = eskf15.ESKF15(spawn_yaw=spawn_yaw_rad)
        # the C++ graph's settings this Python host does not carry out: refused, not ignored
        if not hasattr(self.e, "_f_set_orch_config") and not eskf15.LEVEL_FC_IN_FLIGHT:
            raise RuntimeError("ESKF15_LEVEL_FC_IN_FLIGHT 0 is the C++ filter's (--native-est on, or the ROS 2 graph)")
        if params.get("ESKF15_IMU_LAG_S"):
            raise RuntimeError("ESKF15_IMU_LAG_S is the C++ estimator's (--native-est on, or the ROS 2 graph)")
        if params.get("ESKF15_ACC_LAG_S"):
            raise RuntimeError("ESKF15_ACC_LAG_S is the C++ estimator's (--native-est on, or the ROS 2 graph)")
        self.lock = threading.Lock()
        self.log = log
        self.t_prev = None
        self.n = 0
        self.rest_buf = []                 # (a_frd, w_frd) while collecting
        self.collect_rest = False
        self.throttle_cmd = 0.0
        self.on_pad = False                # armed on the pad, motors running, not lifted: ZUPT ungated
        self.n_pad_zupt = 0
        self.t_pad_update = -math.inf      # the last at-rest / pad-ZUPT update (PAD_UPDATE_MIN_DT)
        self.predict_enabled = False
        self.max_predict_ms = 0.0
        self.recent = collections.deque(maxlen=256)    # (t, |w| deg/s, ||a| - g| m/s2)

    def on_attitude(self, t, roll_deg, pitch_deg):
        """The FC's roll/pitch as a gravity direction, in flight (eskf15.update_level_fc):
        Betaflight's pitch is positive nose-down, the filter's FRD is not."""
        with self.lock:
            if self.predict_enabled:
                self.e.update_level_fc(math.radians(roll_deg), -math.radians(pitch_deg), cap_us=int(t * 1e6))

    def convert(self, acc, gyr):
        a = self.axes.to_frd(np.asarray(acc, float) * (G / ACC_1G))
        w = self.axes.to_frd(np.radians(np.asarray(gyr, float) / GYRO_PER_DPS))
        return a, w

    def on_imu(self, t, acc, gyr):
        a, w = self.convert(acc, gyr)
        with self.lock:
            self.recent.append((t, float(np.degrees(np.linalg.norm(w))), abs(float(np.linalg.norm(a)) - G)))
            if self.collect_rest:
                self.rest_buf.append((a, w))
            if not self.predict_enabled:
                self.t_prev = t
                return
            if self.t_prev is None:
                self.t_prev = t
                return
            dt = t - self.t_prev
            self.t_prev = t
            t0 = mono()
            self.e.predict(a, w, dt, t_us=int(t * 1e6))
            if not self.e.armed and t - self.t_pad_update >= PAD_UPDATE_MIN_DT:
                # At most PAD_UPDATE_MIN_DT apart, whatever the IMU rate: each update is fused
                # with a fixed per-sample sigma (eskf15 SIGMA_ZUPT/LVL/GB), so 200 Hz would
                # be 4x the confidence the pad was tuned at (~50 Hz), on samples the FC's
                # filters correlate, and ~1 ms each on the Orin (2026-09-19).
                self.t_pad_update = t
                # Zero-velocity and levelling updates until LIFTOFF, whatever the
                # throttle: the ESKF's own rest detector (|w|, ||a|-g| over 0.5 s)
                # gates them, so motors at idle can only stop them, never corrupt
                # them. The hover and course laws fly on the ESKF alone, so every
                # second free-integrating on the pad is altitude error (TODO 4).
                # Motors running do stop them (run 0023: vz -0.25 m/s at liftoff after
                # 8 s armed on the pad), so while the sequence says the drone is on the
                # pad (ARMED_IDLE, RAMP) the ZUPT alone runs ungated: v = 0 is a fact
                # there, the levelling under that vibration is not.
                if not self.e.update_at_rest(a, w) and self.on_pad:
                    if self.e.update_zupt():
                        self.n_pad_zupt += 1
            self.max_predict_ms = max(self.max_predict_ms, (mono() - t0) * 1e3)
            self.n += 1
            if self.n % 5 == 0:
                p, v, eul, sig = self._pose_locked()
                self.log.pub("est", ("px", "py", "pz", "vx", "vy", "vz", "roll_deg", "pitch_deg",
                                     "yaw_deg", "sig_p", "at_rest", "armed", "sig_v",
                                     "ab_x", "ab_y", "ab_z", "wb_x_dps", "wb_y_dps", "wb_z_dps"),
                             (*p, *v, *np.degrees(eul), sig, int(self.e.at_rest), int(self.e.armed),
                              float(math.sqrt(max(np.trace(self.e.P[self.m.IV, self.m.IV]), 0.0))),
                              *self.e.ab, *np.degrees(self.e.wb)), t)

    def motion(self, window_s):
        """(max |w| deg/s, max ||a| - g| m/s2) over the last window_s, or None if no samples."""
        now = mono()
        with self.lock:
            s = [(w, da) for t, w, da in self.recent if now - t <= window_s]
        if not s:
            return None
        return max(w for w, _ in s), max(da for _, da in s)

    def _pose_locked(self):
        e = self.e
        eul = self.m.quat_to_euler(e.q)
        sig = float(math.sqrt(max(np.trace(e.P[self.m.IP, self.m.IP]), 0.0)))
        return e.p.copy(), e.v.copy(), np.asarray(eul, float), sig

    def pose(self):
        with self.lock:
            return self._pose_locked()

    def rest_window(self, seconds):
        with self.lock:
            self.rest_buf = []
            self.collect_rest = True
        time.sleep(seconds)
        with self.lock:
            self.collect_rest = False
            buf = self.rest_buf
        if not buf:
            return {"n": 0}
        A = np.array([a for a, _ in buf])
        W = np.array([w for _, w in buf])
        a_mean = A.mean(axis=0)
        return {"n": len(buf), "a_mean": a_mean, "a_norm": float(np.linalg.norm(a_mean)),
                "a_std": float(A.std(axis=0).max()), "w_mean": W.mean(axis=0),
                "w_std": float(W.std(axis=0).max()), "w_samples": W}

    def seed(self, stats, yaw_rad):
        with self.lock:
            self.e.seed_from_rest(stats["a_mean"], w_samples=stats["w_samples"], yaw=yaw_rad)
            resid = self.e.at_rest_residual(stats["a_mean"])
            self.predict_enabled = True
            self.t_prev = None
        return resid

    def set_armed(self):
        with self.lock:
            self.on_pad = False
            self.e.set_armed(True)


# ============================================================ altitude ======
class BaroFilter:
    """Alpha-beta filter on the FC's baro altitude (MSP_ALTITUDE, ~10 Hz, 1 cm steps).
    Betaflight 4.4's vario field reads 0 on this FC even while the drone moves (Bilbo
    2026-09-16, run 0016), so the climb rate comes from here. Updated once per new
    sample; between samples it returns the last estimate."""

    def __init__(self, alpha, beta):
        self.alpha, self.beta = alpha, beta
        self.reset(0.0)

    def reset(self, z, t=None):
        self.z, self.vz, self.t = z, 0.0, t

    def update(self, z_meas, t):
        if self.t is None:
            self.reset(z_meas, t)
            return self.z, self.vz
        dt = t - self.t
        if dt <= 0:
            return self.z, self.vz
        dt = min(dt, 0.5)
        pred = self.z + self.vz * dt
        r = z_meas - pred
        self.z = pred + self.alpha * r
        self.vz = self.vz + self.beta * r / dt
        self.t = t
        return self.z, self.vz


# ============================================================ logging =======
from seqlib.runlog import (FlightLog, KeyPoller, provenance,  # noqa: E402,F401  (moved 2026-09-20)
                           provenance_line)

class FlightLaw(Controller):
    """The hover law: altitude loop on top of level sticks (angle) or a P attitude
    loop (acro). `course()` is where the spline controller plugs in later."""

    def __init__(self, a, fc_rates):
        self.a = a
        self.rates = fc_rates
        self.thr_prev = None
        self.alt_i = 0.0
        self.lifted = False
        self.i_active = False

    def reset(self, thr_now):
        self.thr_prev = thr_now
        self.alt_i = 0.0
        self.lifted = False
        self.i_active = False

    def sticks_level(self, roll_deg, pitch_deg):
        """Roll/pitch sticks that hold level. angle: 0. acro: rate = -Kp * angle."""
        a = self.a
        if a.fc_mode == "angle":
            return 0.0, 0.0
        rr = -a.att_kp * roll_deg
        rp = -a.att_kp * pitch_deg
        lim = a.max_rate_dps
        rr, rp = max(-lim, min(lim, rr)), max(-lim, min(lim, rp))
        sr, sp = self.stick_for_rate(rr), self.stick_for_rate(rp)
        return sr * a.stick_signs[0], sp * a.stick_signs[1]

    def stick_for_rate(self, rate_dps):
        """Inverse of Betaflight's BETAFLIGHT rates: r = 200*R*f/(1 - |f|*s)."""
        R, s = self.rates
        f = rate_dps / (200.0 * R + abs(rate_dps) * s) if (200.0 * R + abs(rate_dps) * s) > 0 else 0.0
        return max(-1.0, min(1.0, f))

    def limits(self):
        """(u_min, u_max) for the current state: on the ground idle..hover+band, once
        lifted hover-band..hover+band, both inside idle..--max-throttle."""
        a = self.a
        u_max = min(a.max_throttle, a.hover_throttle + a.thr_band)
        u_min = a.idle_throttle if not self.lifted else max(a.idle_throttle, a.hover_throttle - a.thr_band)
        return u_min, u_max

    def throttle(self, z_ref_up, vz_ref_up, z_up, vz_up, dt, integrate=True):
        """Conservative altitude PID around --hover-throttle (measured, or the guess):
        u = hover + Kp*e + Kd*(vz_ref - vz) + I, then clamped to limits() and slew-limited.

        Anti-windup, all of it:
          - no integration until the drone has lifted (z_up > --liftoff-m once since
            engage): on the ground the error only grows, which is what wound the
            integrator to its clamp in the 2026-09-16 dry run
          - no integration unless |e| < --alt-i-band-m (the integrator trims a hover,
            it does not fly the climb)
          - no integration when the caller says not to (LAND)
          - conditional integration: frozen while the unclamped output is past a limit
            in the direction the error would push it
          - the integrator is clamped to +-alt_i_max
        """
        a = self.a
        if z_up > a.liftoff_m:
            self.lifted = True
        e = z_ref_up - z_up
        u_min, u_max = self.limits()
        u_unsat = a.hover_throttle + a.alt_kp * e + a.alt_kd * (vz_ref_up - vz_up) + self.alt_i
        pushing_past = (u_unsat >= u_max and e > 0) or (u_unsat <= u_min and e < 0)
        self.i_active = (integrate and self.lifted and abs(e) < a.alt_i_band_m and not pushing_past and dt > 0)
        if self.i_active:
            self.alt_i = max(-a.alt_i_max, min(a.alt_i_max, self.alt_i + a.alt_ki_level * e * dt))
        u = max(u_min, min(u_max, a.hover_throttle + a.alt_kp * e + a.alt_kd * (vz_ref_up - vz_up) + self.alt_i))
        if self.thr_prev is not None and dt > 0:
            step = a.thr_slew * dt
            u = max(self.thr_prev - step, min(self.thr_prev + step, u))
        self.thr_prev = u
        return u

    def step(self, dt, roll_deg, pitch_deg, z_ref_up, vz_ref_up, z_up, vz_up, integrate=True):
        """One tick of the level law -> Command.

        The caller used to assemble this by hand and set self.thr as a side
        effect; the throttle is returned now, like every other law's. Same
        calls in the same order, so the numbers are unchanged.
        """
        sr, sp = self.sticks_level(roll_deg, pitch_deg)
        thr = self.throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt, integrate=integrate)
        u_min, u_max = self.limits()
        return Command(sticks=(sr, sp, 0.0), throttle=thr,
                       att_ref=np.zeros(2), w_cmd=np.zeros(3),
                       diag=dict(u_min=u_min, u_max=u_max, alt_i=self.alt_i,
                                 i_active=self.i_active, lifted=self.lifted))

    def course(self):
        raise NotImplementedError("the course is the spline controller behind the plant layer "
                                  "(START_SEQUENCE.md phase D); this file ends at the hover")


# ============================================================ sequence ======
class StartSequence:

    def __init__(self, a):
        self.a = a
        self._native_det = None                   # native_status's detector import check, once
        self._learned_status = None               # --gate-detector learned: the model's self-test, once
        self._netdet_recent = []                  # ... and the worker's last NETDET_RECENT netdet records
        self._learned_pad_said = False            # the pad smoke line, once (learned_pad_smoke)
        # --native-fc on: the FC link in C++ (fc_link_native); refused here, before anything
        # opens, when the module is not built (getattr: a namespace from an older caller)
        self._fc_native = getattr(a, "native_fc", "off") == "on"
        if self._fc_native:
            import fc_link_native                 # noqa: F401  (ImportError names the build)
        # --native-ctl on: the control laws in C++ (seqlib.native_ctl), refused the same way
        self._ctl_native = getattr(a, "native_ctl", "off") == "on"
        if self._ctl_native:
            import seqlib.native_ctl              # noqa: F401  (ImportError names the build)
        # --native-cam on: the camera and the run's video in C++ (seqlib.native_cam), refused the same way
        self._cam_native = getattr(a, "native_cam", "off") == "on"
        if self._cam_native and a.camera != "off":
            import seqlib.native_cam              # noqa: F401  (ImportError names the build)
        # --native-log on: the session's records in C++ (seqlib.native_log), refused the same way
        self._log_native = getattr(a, "native_log", "off") == "on"
        if self._log_native:
            import seqlib.native_log              # noqa: F401  (ImportError names the build)
        self.phase = "SETUP"
        self.t_phase = mono()
        self.stop_requested = False
        self.link = None
        self.tx = None
        self.poller = None
        self.est = None
        self.log = None
        self.law = None
        self.baro = None
        self.hover = None
        self.course_race = None
        self.yaw_plan = None
        self._yaw_target = None
        self.circle = None
        self.gate = None                    # gate_hold.GateHold while GATE_HOLD runs
        self.gate_source = None
        self.rc_tuning = None
        self.camera = None
        self.boxes = []
        self.rates = (0.55, 0.75)
        self.override_cfg = None            # (ok, detail)
        self.aux_ranges = []                # from the dump / CLI / fake
        self.flights = []                   # meta of every closed run
        self.verdict = []
        self._verdict_ok = {}
        self._tick_t = mono()
        self._control_gen = 0
        self._reset_flight()

    def _reset_flight(self):
        self.killed = False
        self.engaged = False
        self.handback = False
        self.land_reason = None
        self.end_reason = None
        self.thr = 0.0
        self.warned = set()
        self._error_t = {}                     # rate-limited ERRORs: key -> [last report, swallowed since]
        self.set_control_errors = 0
        self.telemetry_stale = False           # owner 2026-11-18: stale FC telemetry in the air = level hold, never a land
        self.telemetry_stalls = 0
        self.telemetry_stale_ticks = 0
        self._telemetry_stale_t0 = 0.0
        self.cells = getattr(self, "cells", 0)
        self.have_baro = getattr(self, "have_baro", False)
        self.alt0 = None
        self._start_refused = None
        self._ramp_hold = 0.0                  # s of RAMP spent at idle waiting for the pad pitch
        self.pad_pitch = None                  # the pad's camera-pitch record (meta.json)
        self._pitch = 0.0                      # --camera-pitch pad: rad; None while measured (start_gate/start_map)
        self._pitch_ds = []
        self._pitch_t0 = None                  # when the measurement started (engage)
        self._pitch_gate = "the gate"          # what it is measured on, for the console
        self._v_over_since = None
        self._tilt_over_since = None           # --max-tilt-persist-s: when the tilt went over the kill's bar
        self.u_hover = self.a.hover_throttle   # hover_throttle_now(): the hover at the battery's voltage
        self.v_bat_f = None                     # the loaded voltage it uses, low-passed; None until airborne
        self._v_bat_t = None
        self._loaded_t = None
        self.z_ref_up = 0.0
        self._step_i = -1                      # --hover-alt-steps: -1 = the first dwell, at --hover-alt
        self._step_t = None                    # when the reference reached the current step
        self._hover_vz = 0.0                   # the profile's slew this tick, m/s up (vz_ref in HOVER)
        self.t_flying = None
        self.t_armed = None
        self.t_disarmed = None
        self._touch_t = None
        self._lowthr_t = None
        self._still_t = None
        self._engage_t = None
        self._override_seen_off = False
        self._loop_n = 0
        self.circle_state = None
        self.circle_done = False
        self.sysid = None                      # hover_controller.StepReference, --sysid-arm
        self.sysid_done = False
        self._sysid_seg = -1
        self.gate_done = False
        self.gate_state = None
        self.t_gate_hold = None                   # when the hold point was reached
        self.t_gate_rehover = None                # when the re-hover point was reached (--gate-transit-m)
        self._gate_sub = None                     # the hold's sub-phase last logged as an event
        self.anchor = None                        # gate_hold.GateAnchor, fed from engage while a --gate-source runs
        self.mapfuse = None                       # map_fusion.MapFusion with --gate-map: the 11 openings, from engage
        self._map_t0 = None
        self._map_init = None                     # the pad's start pose from gate 1 (map_fusion.init_from_gate)
        self.gate = None
        self._gate_land_asked = False
        self.ff = (np.zeros(2), np.zeros(2))      # the reference's v and a, NED horizontal
        self.tracker = None
        self.course = None
        self.course_state = None
        self._hold = None                         # --course-lost hold: the hold's state while the track is lost

    # ----------------------------------------------------------- session ---
    def phase_state(self):
        return self.phase, self.t_phase

    def open_session(self):
        a = self.a
        self.log = self._flight_log_class()(a.runs_dir, a.preroll_s)
        self.log.console = a.console
        self.ros_bridge = None
        if getattr(a, "ros_bridge", "off") == "on":
            # stage R2: every record also goes out as a ROS 2 message (publish only)
            from seqlib.ros_bridge import RosBridge
            self.ros_bridge = RosBridge()
            self.ros_bridge.attach(self.log)
        if a.console == "problems":
            self.log.event("info", "console: problems only -- a check prints here only when it FAILs or WARNs; "
                                   "every check is in events.txt")
        self.log.event("info", f"start_sequence {'FAKE ' if a.fake else ''}{'DRY RUN ' if a.dry_run else ''}"
                               f"{'SERVICE ' if a.service else ''}drone={a.drone or '-'} fc_mode={a.fc_mode} "
                               f"hover_alt={a.hover_alt} hover_throttle={a.hover_throttle} runs={a.runs_dir}")
        self._record_resolved(a)
        self.log.event("info", f"control {a.control}: altitude kp {a.alt_kp:.4g} kd {a.alt_kd:.4g} ki {a.alt_ki:.4g} "
                               + (f"(from omega {a.alt_omega:g} rad/s, zeta {a.alt_zeta:g}, thrust ~ throttle^"
                                  f"{a.thrust_map_exp:g} at hover {a.hover_throttle:.3g}) " if a.alt_gains_derived else "")
                               + f"(level law ki {a.alt_ki_level}), hover-law floor {a.thr_floor_frac:g} x hover; "
                               f"position kp {a.pos_kp} kd {a.pos_kd} ki {a.pos_ki}; "
                               f"attitude kp {a.att_kp} kd {a.att_kd}, yaw kp {a.yaw_kp}"
                               + (" -- proportional only: no damping, no integrators" if a.control == "p" else
                                  " -- no integrators" if a.control == "pd" else ""))
        if a.law == "course":
            # on the pad, before the arm: the course law's numbers were first printed at
            # enter_course, after the takeoff, and kx / kv were printed nowhere
            _a_h = course_a_h_max(a)
            self.log.event("info", f"course law: kx {a.course_kx_xy:g}/{a.course_kx_z:g} kv {a.course_kv_xy:g}/"
                                   f"{a.course_kv_z:g} ki {a.course_ki_xy:g}/{a.course_ki_z:g} (xy/z), integral clamps "
                                   f"{a.course_int_max_xy:g}/{a.course_int_max_z:g} m/s2; tilt {a.course_tilt_max_deg:g} deg "
                                   f"= {_a_h:.2f} m/s2 horizontal, slew {a.course_att_slew_dps:g} deg/s, position error "
                                   f"clamp {a.course_ex_max:g} m; governor a_lat {a.course_a_lat_max:g} m/s2 "
                                   f"({100.0 * a.course_a_lat_max / _a_h:.0f} % of the tilt limit), lead "
                                   f"{a.course_max_lead:g} m; attitude k {a.course_k_att:g} damp {a.course_k_damp:g}"
                                   + ("" if getattr(a, "course_law", "pq1") == "pq1" else
                                      f"; LAW {a.course_law} (unflown): terms {a.course_ohio_terms or 'none'}; "
                                      f"feed-forward {a.course_ff_lead_s:g} s ahead ({a.course_ff_lead_thr_s:g} vertical), "
                                      f"ANGLE lead {a.course_att_lead_s:g} s, drag dx/dy {a.course_drag_dx:g}/"
                                      f"{a.course_drag_dy:g} 1/s + {a.course_drag_kq:g}/m |v|, body-z "
                                      f"{a.course_drag_dz:g} 1/s, yaw flat {a.course_yaw_flat}, motor exponent "
                                      f"{a.course_ohio_motor_exp:g}, yaw accel "
                                      f"{a.course_yaw_accel_dps2:g} deg/s2 (a term off reads none of its numbers)"))
            # --course-law ohio's throttle_curve: the FC's throttle path, read from its dump here, on the pad
            self._fc_thr = fc_throttle_path(a)
            if self._fc_thr is not None:
                _u = float(a.hover_throttle or 0.0)
                self.log.event("info", f"course throttle: the FC's own path from {self._fc_thr.source} (thr_mid "
                                       f"{self._fc_thr.fc['thr_mid']:g} thr_expo {self._fc_thr.fc['thr_expo']:g}, thrust_linear "
                                       f"{self._fc_thr.fc['thrust_linear']:g}, min_check {self._fc_thr.fc['min_check']:g}, dynamic "
                                       f"idle {'on' if self._fc_thr.fc['dyn_idle_min_rpm'] > 0 else 'off'}), motor thrust ~ output^"
                                       f"{self._fc_thr.motor_exp:g}" + (f"; the hover stick {_u:g} is a collective of "
                                       f"{self._fc_thr.collective(_u):.3f}" if _u > 0 else ""))
            if a.course_a_lat_max > 0.8 * _a_h:
                self.log.event("info", f"WARN course: the governor's a_lat {a.course_a_lat_max:g} m/s2 is over 80 % of "
                                       f"what the tilt limit gives ({_a_h:.2f} m/s2 at {a.course_tilt_max_deg:g} deg): a "
                                       "bend taken at the governor's speed leaves the feedback nothing (Frodo 0160: on "
                                       "the 10 deg clamp 4.5 s, error 0.24 -> 1.07 m). Lower --course-a-lat-max or raise the tilt")
            self.log.event("info", f"course lost track: {self._lost_describe()}")
        self.log.event("info", (f"hover throttle {a.hover_throttle:.3f} at {a.hover_v_ref:.2f} V loaded, scaled in flight "
                                f"by (V_ref / V)^{a.hover_v_exp:g} on the battery low-passed {a.hover_v_tau_s:g} s "
                                f"(hover law and the course's thrust map; the pad's unloaded voltage is not used)")
                       if a.hover_v_ref > 0 else f"hover throttle {a.hover_throttle:.3f}, constant (no --hover-v-ref)")
        if a.hover_alt_steps:
            self.log.event("info", f"hover profile: {a.hover_step_s:g} s at {a.hover_alt:g} m, then "
                                   f"{' -> '.join(f'{z:g}' for z in a.hover_alt_steps)} m round and round, "
                                   f"{a.hover_step_s:g} s at each, the reference slewed at {a.climb_mps:g} up / "
                                   f"{a.descent_mps:g} m/s down, until --hover-s {a.hover_s:g} s or a land rule "
                                   f"(ceiling --fence-up {a.fence_up:g} m)")
        if a.config_used:
            self.log.event("info", f"settings from {a.config_used}")
        # The revision and the binaries this session is flying, in events.txt and in
        # meta.json (see `provenance`). Once per session, before anything arms.
        self.provenance = provenance()
        self.log.event("info", provenance_line(self.provenance))
        if a.fake:
            self.link = FakeLink(hover_throttle=a.fake_hover_throttle, pilot=FakePilot(a.fake_pilot),
                                 phase_fn=self.phase_state, mask=a.override_mask if a.fake_mask is None else a.fake_mask,
                                 start_armed=a.fake_pilot == "armed_at_start", tilt_s=a.fake_tilt_s,
                                 angle_mode=a.fake_angle if a.fc_mode == "angle" else "off",
                                 thrust_map_exp=a.thrust_map_exp).open()
            self._wait_disarmed_at_start(self.link)
            if a.mask_check != "skip":
                self._override_config(*self.link.cli_config())
        else:
            probe = self._link_class()(a.port, a.baud).open()
            try:
                self._wait_disarmed_at_start(probe)
            finally:
                probe.close()
            if a.mask_check == "dump":
                try:
                    path, why = resolve_fc_dump(a.drone, a.fc_dump)
                except FcDumpError as e:                     # an ambiguous or missing named dump: PREFLIGHT says so and does not pass
                    self.override_cfg = (False, str(e))
                    self.log.event("warn", str(e))
                else:
                    if path is None:
                        self.override_cfg = (False, f"no fc_config/{a.drone or '<drone>'}/*/dump_all.txt: "
                                                    "msp/fc_override_mask.py N dumps the FC there (or fc_backup.py, copied in)")
                        self.log.event("warn", self.override_cfg[1])
                    else:
                        from seqlib import launch_record as lr
                        a.resolved_settings["fc_dump"] = lr.file_entry(path, why)
                        self.log.event("info", f"override mask and aux table from the saved dump {path} ({why}) sha256 {a.resolved_settings['fc_dump'].get('sha256')}")
                        self._override_config(*read_dump_config(path))
                        self.override_cfg = (self.override_cfg[0], self.override_cfg[1] + f" (from {path})")
                        from seqlib.link import acc_lag_problem      # the accelerometer lead must fit the FC's filter
                        why = acc_lag_problem(path, params.get("ESKF15_ACC_LAG_S"))
                        if why:
                            self.override_cfg = (False, self.override_cfg[1] + "; " + why)
                            self.log.event("warn", why)
            elif a.mask_check == "cli":
                try:
                    self.log.event("info", "reading the override mask and aux table over the CLI (the FC reboots)")
                    self._override_config(*read_override_config(a.port, a.baud))
                except Exception as e:
                    self.override_cfg = (False, f"CLI read failed: {e}")
                    self.log.event("warn", self.override_cfg[1])
            self.link = self._link_class()(a.port, a.baud).open()
        self.boxes = self._box_names()
        self.rates = self._rate_profile()
        # DET_RS_CORRECT: the FC gyro ring the frames' motion hints come from (seqlib/motion_hint.py).
        # None with the switch off: _on_imu does nothing more than it did.
        self.motion_src = None
        if params.get("DET_RS_CORRECT", live=True):
            from seqlib.motion_hint import MotionHintSource
            self.motion_src = MotionHintSource(float(params.get("DET_RS_READOUT_MS", live=True)) * 1e-3)
        self.poller = (NativePoller if self._fc_native else Poller)(self.link, self._on_imu, self.log, poll_hz=a.poll_hz,
                                                                    on_att=self._on_att).start()
        self.log.event("info", "FC polls: " + ", ".join(f"{k} {1 / v[1]:g} Hz" for k, v in self.poller.STREAMS.items())
                               + (", imu every free request" if self.poller.imu_fill else "")
                               + f"; RC stream {a.rc_hz:g} Hz")
        # Stream from the start, for the whole session. Bench 2026-09-16: with the override
        # switch on and no MSP frame since boot the FC goes RX_FAILSAFE and DROPs, and with
        # frames it freezes on the last one, so "send nothing until ready" left the pilot with
        # no throttle (run 0018). Throttle minimum until a phase says otherwise.
        # --walk: nobody flies and nothing may reach the FC but requests, so no stream at all.
        if a.walk > 0:
            self.log.event("info", "walk: no RC stream; read-only towards the FC")
        else:
            self.start_stream()
        if a.camera != "off":
            self._start_camera()
        time.sleep(1.5)                          # let every stream report once

    def _record_resolved(self, a):
        """What this run resolved instead of defaulting silently -- the drone and where its name came from, the calibration file and
        its sha256, the serial port and which rule chose it -- in the events and in meta.json (args.resolved_settings), the
        sequencer-side twin of the bundle's launch_settings (tools/ros2/bundle.py)."""
        import camera_model
        from seqlib import launch_record as lr
        from seqlib.consts import DEFAULT_PORT_WHY
        cp = camera_model.provenance()
        prov = (getattr(a, "config_provenance", {}) or {}).get("port", "default")
        a.resolved_settings = dict(
            drone=lr.entry(a.drone, getattr(a, "drone_source", "?")),
            calibration=(lr.file_entry(cp["calibration_path"], cp["calibration_source"]) if cp["calibration_path"]
                         else lr.entry(None, "DET_CALIB false: the sim pinhole")),
            serial_port=lr.entry(str(a.port), prov if prov != "default" else DEFAULT_PORT_WHY))
        r = a.resolved_settings
        self.log.event("info", f"drone {r['drone']['value']} ({r['drone']['source']}); calibration "
                               f"{r['calibration']['value']} sha256 {r['calibration'].get('sha256')} ({r['calibration']['source']}); "
                               f"serial port {r['serial_port']['value']} ({r['serial_port']['source']})")

    def _override_config(self, mask, aux_text):
        self.aux_ranges = parse_aux(aux_text)
        self.override_cfg = check_override_config(mask, self.aux_ranges, self.a.override_mask)
        self.log.event("info", f"override config: {self.override_cfg[1]}")

    def _wait_disarmed_at_start(self, link):
        """A restart mid-flight finds the FC armed: send nothing until the pilot disarms."""
        warned = 0.0
        while not self.stop_requested:
            try:
                st = link.status()
            except (MSPError, MSPTimeout) as e:
                if mono() - warned > 10.0:
                    self.log.event("warn", f"FC not answering yet: {e!r}")
                    warned = mono()
                time.sleep(0.5)
                continue
            if not st["armed"]:
                if self.phase == "BOOT_ARMED":
                    self.log.event("info", "FC disarmed; starting")
                return
            if self.phase != "BOOT_ARMED":
                self.set_phase("BOOT_ARMED", "the FC is already armed: sending nothing until the pilot disarms")
            time.sleep(0.2)

    def _start_camera(self):
        a = self.a
        try:
            import sysid_logger as slog
            cfg = slog.flight_camera(a.camera_cfg, a.camera_fps)    # --camera-fps: this run only; the yaml stays
            if a.gate_source == "camera":
                cfg.update(tap=True, tap_width=int(a.gate_tap_width))
            cam_cls = slog.CameraCapture
            if getattr(self, "_cam_native", False):
                from seqlib.native_cam import NativeCameraCapture as cam_cls      # stage 5 of the C++ port
            cam = cam_cls(cfg, self.log, a.preroll_s, test_source=(a.camera == "test"),
                          record_ring=self.log)
            cam.start()
            self.camera = cam
            self.camera_fps = float(cfg["fps"])
        except Exception as e:
            self.camera = None
            self.log.event("camera_failed", f"{type(e).__name__}: {e}")

    def _on_imu(self, t, acc, gyr):
        est = self.est
        if est is not None:
            est.on_imu(t, acc, gyr)
            ms = getattr(self, "motion_src", None)
            if ms is not None:
                ms.on_imu(t, est.convert(acc, gyr)[1])

    def motion_at(self, t_cap):
        """DET_RS_CORRECT: the motion hint of a frame captured at t_cap (MotionHintSource.hint), or
        None -- no ring, no estimator, or a frame the ring does not cover."""
        ms, est = getattr(self, "motion_src", None), self.est
        if ms is None or est is None:
            return None
        return ms.hint(t_cap, est)

    def _on_att(self, t, roll_deg, pitch_deg):
        est = self.est
        if est is not None:
            est.on_attitude(t, roll_deg, pitch_deg)

    def _box_names(self):
        """Mode names in flight_mode_flags bit order, from MSP_BOXIDS (MSP_BOXNAMES is a
        jumbo frame on this FC and times out; see msp.BOX_PERMANENT_NAMES)."""
        try:
            return mspmod.box_names_from_ids(self.link.request(mspmod.MSP_BOXIDS, timeout=1.0, retries=2))
        except (MSPError, MSPTimeout, AttributeError):
            return []

    def _rate_profile(self):
        """(rc_rate, super_rate) for the acro stick inverse; defaults if unreadable.
        Keeps the raw MSP_RC_TUNING reply in self.rc_tuning for the hover law."""
        self.rc_tuning = None
        try:
            p = self.link.request(MSP_RC_TUNING, timeout=0.5, retries=1)
            self.rc_tuning = p
            if len(p) >= 8:
                return p[0] / 100.0, p[2] / 100.0      # roll rc_rate, roll srate (BF 4.x: rates R,P,Y at bytes 2-4)
        except (MSPError, MSPTimeout, AttributeError):
            pass
        return 0.55, 0.75

    def _hover_law(self):
        """hover_controller.HoverController from the FC's rate profile and the flags."""
        import hover_controller as hc
        try:
            curves = hc.decode_rc_tuning(self.rc_tuning or b"")
            src = "FC"
        except ValueError as e:                        # short reply, other rates_type, unreadable
            curves = (hc.RateCurve(55, 75, 0), hc.RateCurve(55, 75, 0), hc.RateCurve(57, 70, 0))
            src = f"defaults ({e})"
        a = self.a
        self.log.event("info", "hover law: rate curves from %s: %s; hold=%s att_source=%s" % (
            src, ", ".join(f"rc {c.rc_rate} srate {c.srate} expo {c.expo} -> {c.max_rate_dps():.0f} deg/s"
                           for c in curves), a.hold, a.att_source))
        cls = hc.HoverController
        if getattr(self, "_ctl_native", False):
            from seqlib.native_ctl import NativeHoverController as cls      # stage 3c of the C++ port
        return cls(hc.HoverGains.from_args(a), curves, a.stick_signs, a.hold)

    def modes_active(self):
        rec = self.poller.last.get("status")
        if rec is None or not self.boxes:
            return None
        flags = rec[1]["flight_mode_flags"]
        return [name for i, name in enumerate(self.boxes) if flags & (1 << i)]

    def override_on(self):
        modes = self.modes_active()
        return None if modes is None else any("OVERRIDE" in m.upper() for m in modes)

    def armed(self):
        rec = self.poller.last.get("status")
        return None if rec is None else rec[1]["armed"]

    def baro_alt(self):
        """True when altitude comes from the FC baro: the level law only, with a baro, not
        --alt-source eskf, and no --gate-source. The hover and course laws fly on the ESKF
        (decision 2026-09-16), and so does everything with a gate in the loop: the PnP
        corrects the ESKF, the ESKF is the only altitude (decision 2026-09-16, evening)."""
        return (self.have_baro and self.a.alt_source != "eskf" and self.a.law == "level"
                and self.a.gate_source == "none")

    def z_up(self):
        """(z_up, vz_up) relative to the pad: the FC baro through BaroFilter for the level
        law (baro_alt), else the ESKF."""
        if self.baro_alt():
            rec = self.poller.last.get("altitude")
            if rec is not None and self.alt0 is not None:
                return self.baro.update(rec[1]["alt_m"] - self.alt0, rec[0])
        p, v, _, _ = self.est.pose()
        return -float(p[2]), -float(v[2])

    def fc_throttle(self):
        """The FC's throttle channel as a fraction 0..1 from the MSP_RC readback -- whoever
        holds it, the pilot's radio or this process -- or None without a fresh reading."""
        rec = self.poller.last.get("rc")
        if rec is None or mono() - rec[0] > 0.5 or len(rec[1]) <= FN_THROTTLE:
            return None
        return (rec[1][FN_THROTTLE] - RC_MIN) / 1000.0

    def rc_echo(self):
        """(ok, detail): MSP_RC (function order) shows the value this process is sending on
        every stick in --override-mask; the others belong to the pilot's radio."""
        rec = self.poller.last.get("rc")
        if rec is None or mono() - rec[0] > 0.5 or self.tx is None:
            return False, "no fresh MSP_RC readback"
        want = self.tx.snapshot()
        mine = [(name, fn) for name, fn in (("roll", FN_ROLL), ("pitch", FN_PITCH), ("yaw", FN_YAW),
                                            ("throttle", FN_THROTTLE)) if self.a.override_mask & (1 << FN_TO_RAW[fn])]
        off = {name: (rec[1][fn], want[FN_TO_RAW[fn]])
               for name, fn in mine if fn >= len(rec[1]) or abs(rec[1][fn] - want[FN_TO_RAW[fn]]) > 5}
        names = "+".join(n for n, _ in mine)
        return not off, (f"FC echoes the MSP {names}" if not off else f"FC value vs sent: {off}")

    def _worker_params(self):
        """The parameter layers the detector's process gets (vision_proc.worker applies them
        before it imports anything): this process's (params.export()) plus DET_CALIB_FRAME_W,
        the tap width camera_model scales the intrinsics to. That one is for the WORKER only,
        as it was when it went through os.environ: this process's camera_model is imported at
        parse time, at the calibration's own width, and only uses what does not scale (the
        lever arm, the tilt, the field's angles)."""
        rows = list(params.export())
        a = self.a
        rows += worker_rows(a, params)            # --gate-map-pose-cov: the worker measures each fix's covariance
        if a.gate_source == "camera" and a.gate_tap_width > 0:
            rows.append(["DET_CALIB_FRAME_W", float(int(a.gate_tap_width)), "derived: --gate-tap-width"])
        return rows

    # ------------------------------------------------------- preflight ---
    def native_status(self):
        """--native: the C++ estimator and detector asked for are the ones that will run.
        The estimator is built in this process (eskf15.ESKF15 is the native class, or the import
        already failed loudly). The detector runs in its worker, which imports it lazily and only
        logs a failure per frame, so it is imported here in a throwaway process the way the
        worker will: not built for this Python, or an experiment flag it does not implement,
        fails the check instead of flying without sightings. Once per session."""
        a = self.a
        parts = []
        if a.native in ("eskf", "both"):
            import eskf15
            if not getattr(eskf15.ESKF15, "NATIVE", False):
                return False, "estimator: eskf15 was imported before --native took effect (Python filter)"
            parts.append("estimator")
        if a.native in ("detector", "both"):
            if self._native_det is None:
                import subprocess
                # Under any non-classical mode: the v2 modules must import, DET_CORNERS_V2 must
                # have reached the import (it is read once, at import, and the worker is spawned),
                # and -- the invariant a --gate-map run rests on -- the NATIVE class must not
                # override observe_all, since that is where the DET_CORNERS_V2 dispatch lives.
                # A native class that shadowed it would fly the classical cascade with v2 never
                # reached, which is exactly what --gate-map used to be refused for.
                v2 = ("import gate_corners_v2, _gate_v2_native; "
                      "assert g.DET_CORNERS_V2, 'DET_CORNERS_V2 did not reach the import'; "
                      "assert 'observe_all' not in vars(g.GateDetector), "
                      "'the native detector overrides observe_all: a --gate-map run would not reach v2'; "
                      ) if a.gate_detector != "classical" else ""
                # Under a v2 mode the line also says which _gate_v2_native this is -- the CUDA
                # dense stage or the CPU-only module (gpu_status(): 'cuda: Orin (sm_87 ...)' or
                # 'cuda: not built') -- because `sync-drone.sh push` rebuilds it CPU-only without
                # a word (DEPLOY_V2_JETSON.md 3b), and nothing else on the pad would show it.
                code = ("import sys; sys.path[:0] = %r; import params; params.apply_export(%r); "
                        "import gate_detector as g, _gate_native as n; "
                        "assert g.DET_NATIVE, 'DET_NATIVE did not reach the import'; %s"
                        "print('detector (exact fast paths %%s)' %% n.fast_paths()%s)"
                        % ([p for p in sys.path if p], self._worker_params(), v2,
                           (" + ' with the v2 corners, mode %s, ' + (_gate_v2_native.gpu_status() "
                            "if hasattr(_gate_v2_native, 'gpu_status') else 'cuda: not built')" % a.gate_detector)
                           if v2 else ""))
                try:
                    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
                    err = (r.stderr.strip().splitlines() or ["no output"])[-1]
                    self._native_det = ((True, (r.stdout.strip().splitlines() or [""])[-1]) if r.returncode == 0
                                        else (False, f"detector: the import the worker will do failed: {err}"))
                except subprocess.TimeoutExpired:
                    self._native_det = (False, "detector: the import check timed out")
            if not self._native_det[0]:
                return self._native_det
            parts.append(self._native_det[1])
        return True, " and ".join(parts) + " in C++"

    def learned_status(self):
        """--gate-detector learned: the model the worker will build, built in a throwaway process
        with the worker's parameter layers (flight_client/gate_net.py selftest): the file, its
        sha256 against DET_NET_ENGINE_SHA256 and the sidecar, the TensorRT version the engine was
        built by, deserialisation, the graph's shapes against DET_NET_DECODE, then
        DET_NET_SELFTEST_N timed inferences tap -> corners whose p99 must be under
        DET_NET_LAT_P99_MS. Once per session (cached), like native_status."""
        if self._learned_status is None:
            import subprocess
            import tempfile
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
                json.dump(self._worker_params(), fh)
                pf = fh.name
            try:
                r = subprocess.run([sys.executable, os.path.join(REPO, "flight_client", "gate_net.py"), "selftest",
                                    "--params-file", pf], capture_output=True, text=True, timeout=300)
                line = (r.stdout.strip().splitlines() or ["{}"])[-1]
                try:
                    res = json.loads(line)
                except ValueError:
                    res = dict(ok=False, error=(r.stderr.strip().splitlines() or ["no output"])[-1])
            except subprocess.TimeoutExpired:
                res = dict(ok=False, error="the self-test timed out (300 s)")
            finally:
                os.unlink(pf)
            if res.get("ok"):
                m = res.get("model", {})
                detail = (f"{os.path.basename(str(m.get('model')))} sha {str(m.get('sha256'))[:8]}, {m.get('runtime')}, "
                          f"{m.get('decode')} at {m.get('input_wh')}: tap -> corners p50 {res['p50_ms']:.2f} / "
                          f"p99 {res['p99_ms']:.2f} ms over {res['n']} (bar {res['bar_ms']:g})")
            else:
                detail = "REFUSED: %s" % res.get("error", "no result")
            self._learned_status = (bool(res.get("ok")), detail)
        return self._learned_status

    def learned_pad_smoke(self):
        """--gate-detector learned, a WARNING only (an event, never a refusal): what the worker's
        net did on its first NETDET_RECENT frames -- the pad's, gate 1 in view -- from netdet:
        frames with an instance, with a sighting of the net's past the publish gate, and how many
        fell back to the classical. Logged once by _poll_map, as `learned_pad` (OK) or `warn`."""
        r = list(self._netdet_recent)
        if not r:
            return False, "no netdet records yet: the detector worker has not reported a learned frame"
        n = len(r)
        inst = sum(1 for x in r if x["n_inst"] > 0)
        pub = sum(1 for x in r if x["n_net_pub"] > 0)
        fb = sum(1 for x in r if x["used"] == "fallback")
        top = max((x["top_score"] for x in r if x["top_score"] == x["top_score"]), default=float("nan"))
        ms = sorted(x["net_ms"] for x in r)
        return pub > 0, (f"last {n} frames: an instance on {inst}, the net published on {pub}, fallback on {fb}, "
                         f"best score {top:.2f}, net {ms[len(ms) // 2]:.1f} ms median (in the worker)"
                         + ("" if pub > 0 else " -- the net sees no gate it will publish from the pad"))

    def check(self, name, hard, fn):
        try:
            ok, detail = fn()
        except Exception as e:      # a check that crashes is a failed check
            ok, detail = False, f"{type(e).__name__}: {e}"
        self.verdict.append((name, hard, ok, detail))
        return ok

    def preflight_pass(self, armed=False):
        """One evaluation of the ready verdict; True when every hard check passes.
        armed=True (level law, the pilot armed on the ground): the checks that need the
        motors off (disarmed, arming blockers, IMU at rest) are skipped;
        the level law flies on the baro and the FC's ANGLE mode, not the estimator."""
        a = self.a
        self.verdict = []
        st_rec = self.poller.last.get("status")
        st = st_rec[1] if st_rec else None
        self.have_baro = bool(st and st["sensor_flags"] & SENSOR_BARO)

        self.check("MSP link", True, lambda: (
            self.poller.link_error is None and self.poller.ticks > 50 and self.poller.age("status") is not None
            and self.poller.age("status") < 1.0,
            f"{self.poller.ticks} replies, {self.poller.timeouts} timeouts, error {self.poller.link_error}"))
        self.check("FC status", True, lambda: (st is not None, "no MSP_STATUS reply" if st is None else "ok"))
        if not armed:
            self.check("disarmed", True, lambda: (st is not None and not st["armed"], "FC reports ARMED" if st and st["armed"] else "ok"))
        modes = self.modes_active() or []
        if a.fc_mode == "angle":
            self.check("ANGLE mode", a.walk <= 0, lambda: (       # --walk: nothing flies, so a WARN at most
                "ANGLE" in modes or angle_with_override(self.aux_ranges),
                f"active now (modes {modes})" if "ANGLE" in modes else
                ("comes on with the override switch (aux table)" if angle_with_override(self.aux_ranges)
                 else f"not active and not on the override switch (modes {modes})")))
        else:
            self.check("ACRO (no ANGLE/HORIZON)", True, lambda: (
                not any(m in modes for m in ("ANGLE", "HORIZON")), f"modes {modes}"))
        # Betaflight's disarmed stick commands switch the PID profile, and profiles 0/1 are
        # other frames' tunes with vbat_sag_compensation on (onboard/fc_config dump).
        def _pid_profile():
            if st is None:
                return False, "no MSP_STATUS"
            have, want = st["pid_profile"], a.pid_profile
            if have == want:
                return True, f"{want + 1} in the Configurator (CLI profile {want})"
            how = ("on the transmitter (mode 2), disarmed and the override switch off: left stick bottom-left "
                   "(throttle low, yaw full left) and right stick full right (roll right) for ~1 s; the FC "
                   "beeps 3 times" if want == 2 else f"in the Configurator, or the CLI `profile {want}` then `save`")
            return False, (f"FC on {have + 1} in the Configurator (CLI profile {have}), want {want + 1} "
                           f"(CLI {want}); switch {how}")
        self.check("PID profile", a.walk <= 0, _pid_profile)
        if not a.no_override_check:
            self.check("mode names", True, lambda: (bool(self.boxes), f"{len(self.boxes)} modes from MSP_BOXIDS"))
            self.check("override switch off", True, lambda: (
                not any("OVERRIDE" in m.upper() for m in modes),
                "off" if not any("OVERRIDE" in m.upper() for m in modes)
                else "ON: flip it off; flipping it on after the arm is the go"))
            if a.mask_check != "skip":
                self.check("override mask and switches", True, lambda: self.override_cfg or (False, "not read"))
            else:
                self.check("override mask and switches", False, lambda: (False, "not checked (--mask-check skip)"))
        if not armed:
            # --bench: a transmitter that is off reads RXLOSS, and nothing will arm anyway
            self.check("arming blockers", not a.bench, lambda: (
                st is not None and not [r for r in st["arming_disable_reasons"] if r not in ("ARM_SWITCH", "MSP")],
                str(st["arming_disable_reasons"]) if st else "-"))

        rec = self.poller.last.get("attitude")
        self.check("attitude level", True, lambda: (
            rec is not None and max(abs(rec[1]["roll_deg"]), abs(rec[1]["pitch_deg"])) <= a.level_tol_deg,
            "no attitude" if rec is None else f"roll {rec[1]['roll_deg']:.1f} pitch {rec[1]['pitch_deg']:.1f} deg"))

        bat = self.poller.last.get("battery")
        def _bat():
            if bat is None or not bat[1]["voltage_v"]:
                return False, "no battery voltage"
            v = bat[1]["voltage_v"]
            # --cells pins the count (2026-09-22): inferred from the pad voltage, a fresh pack over
            # 25.5 V read as 7S and the in-flight floor became 23.8 V loaded
            pinned = a.cells > 0
            self.cells = a.cells if pinned else max(1, int(math.ceil(v / 4.25)))
            per = v / self.cells
            return per >= a.min_cell_v, (f"{v:.2f} V, {self.cells}S{' (pinned)' if pinned else ' (inferred)'}, "
                                         f"{per:.2f} V/cell (min {a.min_cell_v} on the pad; no floor in flight)")
        self.check("battery", True, _bat)
        self.check("hover throttle", not a.fake, lambda: (
            not a.hover_throttle_is_guess,
            f"{a.hover_throttle} (measured)" if not a.hover_throttle_is_guess else
            f"GUESS {a.hover_throttle:.3f}, not measured on this drone: set drones.<name>.hover_throttle (and hover_v_ref) "
            f"in autonomy.yaml, or give --hover-throttle"))

        self.check("barometer", False, lambda: (self.have_baro, "FC reports a baro" if self.have_baro
                                                else "no baro: altitude from the ESKF only"))
        def _logging():
            age = None if self.log.last_pub_t is None else mono() - self.log.last_pub_t
            free = self.log.disk_free_gb()
            ok = age is not None and age < 1.0 and free >= a.min_free_gb
            return ok, f"last record {age if age is None else round(age, 2)} s ago, {free:.1f} GB free in {self.log.base_dir}"
        self.check("logging", True, _logging)
        def _camera():
            if a.camera == "off":
                return False, "off (--camera off)"
            cam = self.camera
            if cam is None:
                return False, "no camera frames: the camera node is still starting (the engines load first), or it failed (see camera_failed)"
            f0 = cam.frames
            time.sleep(1.0)
            fps = cam.frames - f0
            return fps >= 0.8 * self.camera_fps, f"{fps} frames in 1 s (want {self.camera_fps:.0f})"
        self.check("camera", a.camera != "off", _camera)

        # A fresh filter every pass: seed_from_rest resets attitude and gyro bias but not
        # p, v or P, so re-seeding one filter across a long wait let it drift (Bilbo
        # 2026-09-16: |v| 13 m/s, sig_p 100 m after 5 min in PREFLIGHT).
        if armed:
            self.check("IMU at rest", False, lambda: (True, "skipped: armed (the level law does not use the estimator)"))
            return self._finish_verdict()
        self.est = self._estimator_class()(ImuAxes(a.imu_axes), math.radians(a.spawn_yaw_deg), self.log,
                                           accel_scale=a.accel_scale, sigma_wb0=a.sigma_wb0)
        stats = self.est.rest_window(2.0)
        def _rest():
            if stats["n"] < 20:
                return False, f"{stats['n']} IMU samples in 2 s"
            hz = self.poller.imu_hz()
            ok = (abs(stats["a_norm"] - G) < 0.5 and stats["a_std"] < 0.5
                  and abs(np.degrees(np.linalg.norm(stats["w_mean"]))) < 3.0 and hz >= a.min_imu_hz)
            return ok, (f"{hz:.0f} Hz, |a| {stats['a_norm']:.2f} m/s2 (std {stats['a_std']:.2f}), "
                        f"|w| {np.degrees(np.linalg.norm(stats['w_mean'])):.2f} deg/s (min {a.min_imu_hz} Hz)")
        rest_ok = self.check("IMU at rest", True, _rest)
        if rest_ok:
            resid = self.est.seed(stats, math.radians(a.spawn_yaw_deg))
            # Name the gravity the seed installed. seed_from_rest adopts |a_rest| when it
            # is within ESKF15_G_SEED_TOL (0.30 m/s2) of 9.81, and says nothing when it
            # does. Props turning bias |a| low -- measured -0.136 m/s2 at idle on Bilbo,
            # run 0044 -- and that is well inside the tolerance, so a seed taken with the
            # motors up installs a wrong gravity silently. PREFLIGHT refuses to seed while
            # armed, which is what actually prevents it; this line is how you would know.
            g_seed = self.est.e.g_seed
            g_txt = (f"{g_seed:.4f} m/s2 from the seed" if g_seed is not None
                     else "9.81 m/s2, the seed was outside ESKF15_G_SEED_TOL")
            self.check("estimator seeded", True, lambda: (
                resid < 0.5, f"gravity residual {resid:.3f} m/s2, gravity {g_txt}, "
                             f"spawn yaw {a.spawn_yaw_deg} deg, "
                             f"gyro bias {np.degrees(stats['w_mean']).round(2).tolist()} deg/s"))
        return self._finish_verdict()

    def _finish_verdict(self):
        a = self.a
        if a.native != "off":
            self.check("native modules", True, self.native_status)
        if a.gate_detector == "learned":
            self.check("learned detector", True, self.learned_status)
        if a.native_cuda == "require":
            # CPU-only is an error on this drone (owner, 2026-09-22): the status the native check
            # printed must name a device. gpu_status() strings: "cuda: <device> (sm_NN), runtime ..."
            # when built and answering; "cuda: not built" (the stub), "cuda: not initialised",
            # "cuda: no device (...)", "cuda: failed at ... (...)" otherwise (mask_cuda.cu, _stub.cpp).
            self.check("cuda dense stage", True, self._cuda_status)
        if a.gate_source != "none" and a.camera_pitch == "pad":
            import camera_model
            h = a.pad_camera_height
            self.check("pad camera height", True, lambda: (
                h is not None, f"{h} m, the camera's pitch measured on the pad" if h is not None else
                f"no pad_camera_height_m in {camera_model.DET_CALIB_JSON}: tape the lens above the floor "
                "(calibration/README.md 10b), or --camera-pitch file"))
        if a.fence_box is not None:
            n0, n1, e0, e1, up = a.fence_box
            self.check("geofence", True, lambda: (
                n0 < 0.0 < n1 and e0 < 0.0 < e1 and up > a.hover_alt,
                f"the course's box: N {n0:.1f}..{n1:.1f} m, E {e0:.1f}..{e1:.1f} m, {up:.2f} m up "
                f"(the path to the stop +- {a.fence_margin_m:g} m, {a.fence_back_m:g} m behind the start, "
                f"its top + {a.fence_up_margin_m:g} m), from the pad"))
        else:
            self.check("geofence", True, lambda: (
                a.fence_xy > 0 and a.fence_up > a.hover_alt,
                f"+-{a.fence_xy:.0f} m horizontal, {a.fence_up:.1f} m up, from the pad"))
        ok = not [n for n, hard, good, _ in self.verdict if hard and not good]
        self._report_verdict(ok)
        return ok

    def _cuda_status(self):
        """(ok, detail) of the `cuda dense stage` check, from the line the native check printed."""
        st = self._native_det[1] if self._native_det and self._native_det[0] else "native modules not checked"
        i = st.find("cuda:")
        cuda = st[i:] if i >= 0 else "no cuda status in the native modules line"
        bad = ("not built", "not initialised", "no device", "failed at", "no cuda status", "not checked")
        ok = i >= 0 and "(sm_" in cuda and not any(b in cuda for b in bad)
        return ok, cuda + ("" if ok else " -- CPU-only is refused on this drone (--native-cuda require): "
                                      "install nvcc and rebuild (bash ~/native/build.sh --cuda 1 detector_v2), "
                                      "or --native-cuda allow")

    def _report_verdict(self, ok):
        """Log the checks whose result changed since the last pass (all of them the first
        time and whenever the verdict flips), so a waiting service does not flood the log."""
        now_ok = {n: good for n, _h, good, _d in self.verdict}
        flipped = getattr(self, "_last_ready", None) != ok
        for n, hard, good, d in self.verdict:
            if flipped or self._verdict_ok.get(n) != good:
                self.log.event("check", f"{'PASS' if good else ('FAIL' if hard else 'WARN')} {n}: {d}")
        self._verdict_ok = now_ok
        if flipped:
            fails = [n for n, hard, good, _ in self.verdict if hard and not good]
            self.log.event("verdict", "READY" if ok else f"not ready: {fails}")
        self._last_ready = ok

    # ------------------------------------------------------------- run ---
    def set_phase(self, phase, reason=""):
        if phase == self.phase:
            return
        self.phase = phase
        self.t_phase = mono()
        self._guard_sync()
        self.log.event("phase", f"{phase}{'  (' + reason + ')' if reason else ''}")
        if self.a.fake:
            return
        try:
            os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
            with open(STATE_FILE, "w", encoding="utf-8") as f:
                f.write(f"{phase} {self.log.run_dir or '-'}\n")
        except OSError:
            pass

    def warn_once(self, key, msg):
        if key not in self.warned:
            self.warned.add(key)
            self.log.event("warn", msg)

    def error_rate(self, key, msg, now, period_s=2.0):
        """A rate-limited ERROR event (2026-11-18, owner: nothing in the air stops the flight, it
        reports): the first at once, then at most one per period_s per key, with how many were
        swallowed. SequencerCore::error_rate's twin."""
        rec = self._error_t.get(key)
        if rec is not None and now - rec[0] < period_s:
            rec[1] += 1
            return
        swallowed = rec[1] if rec is not None else 0
        self._error_t[key] = [now, 0]
        self.log.event("ERROR", msg + (f"  (+{swallowed} more since the last report)" if swallowed else ""))

    def kill(self, reason):
        """Throttle to minimum. This process cannot disarm (ARM is the pilot's): with
        override on the motors go to idle, so only for faults where flying on is worse."""
        if self.killed:
            return
        self.killed = True
        self.thr = 0.0
        self.log.event("KILL", reason)
        if self.phase in STREAMING:
            try:
                self.tx.set_control(0.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
            self.set_phase("WAIT_DISARM", reason)

    def _fence_dry(self, p, z_up):
        """--dry-run / --bench: the ceiling and the horizontal fence (the box for --law course)
        evaluated as in flight, but reported instead of landing -- a `fence` event when the
        estimate leaves, naming the rule and what it would have done, and one when it is back.
        Only in the flight phases, the same as the rules themselves."""
        a = self.a
        if self.phase not in ("TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE"):
            self._fence_dry_out = None
            return
        out = None
        if z_up > a.fence_up:
            out = f"above the ceiling: z_up {z_up:.2f} m > fence_up {a.fence_up:g}"
        elif a.law == "hover" and (abs(p[0]) > a.fence_xy or abs(p[1]) > a.fence_xy):
            out = f"outside the fence: p {np.round(p, 1).tolist()} (fence_xy {a.fence_xy:g} m)"
        elif a.law == "course" and a.fence_box is not None:
            n0, n1, e0, e1, _ = a.fence_box
            if not (n0 <= p[0] <= n1 and e0 <= p[1] <= e1):
                out = f"outside the fence box (N {n0:.1f}..{n1:.1f}, E {e0:.1f}..{e1:.1f}): p {np.round(p, 1).tolist()}"
        was = getattr(self, "_fence_dry_out", None)
        if (out and not was) or (was and not out):
            # where the estimate says the drone is relative to the latched gate (the opening
            # centre, world NED): what a tape measure on the floor can be held against
            gate = ""
            an = self.anchor
            if an is not None and an.latched:
                d = np.asarray(an.p_L, float) - np.asarray(p, float)
                gate = (f"; the gate {np.linalg.norm(d):.2f} m away: {d[0]:+.2f} m ahead (N), {d[1]:+.2f} m right (E), "
                        f"{-d[2]:+.2f} m up")
            if out:
                self.log.event("fence", f"DRY RUN, would have landed: {out}{gate}")
            else:
                self.log.event("fence", f"back inside: p {np.round(p, 2).tolist()}, z_up {z_up:.2f} m{gate}")
        self._fence_dry_out = out

    def request_land(self, reason):
        if self.phase in ("TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE") and self.land_reason is None:
            if self.phase == "COURSE" and self.hover is not None:
                # descend where the estimate is now, not back at the hover point the
                # cascade still holds as its reference
                p, _, eul, _ = self.est.pose()
                self.hover.reset(self.thr)
                self.hover.set_reference(p[:2], self.attitude(eul)[2])
                self.ff = (np.zeros(2), np.zeros(2))
            self.land_reason = reason
            self.set_phase("LAND", reason)

    def cut(self, reason):
        """End of a landing (or no liftoff): not a motor cut. SETTLE ramps the throttle
        down at --settle-rate to idle, which on the ground just spins the motors down and in
        the air (a wrong touchdown call) is a slow descent; then WAIT_DISARM."""
        self.set_phase("SETTLE", reason)

    def _start_stall_guard(self):
        """A fresh stall guard; the previous one (if any) sees the generation change and exits.
        --native-fc on: the guard is the transmitter's own check (fc_link_native), told the
        phase (set_phase) and the loop's tick (control) as they change; one writer."""
        if self._fc_native:
            a = self.a
            self._guard_sync()
            self.tx.guard_start(a.stall_s, max(a.idle_throttle, a.hover_throttle - 0.05),
                                lambda: self.warn_once("stall", "control loop stalled: streaming level at the last throttle"))
            return
        self._control_gen += 1
        threading.Thread(target=self.stall_guard, name="stall-guard", daemon=True).start()

    def _guard_sync(self):
        """--native-fc on: what stall_guard reads, handed to the transmitter's guard."""
        if self._fc_native and self.tx is not None:
            self.tx.beat(self._tick_t)
            self.tx.guard_state(self.phase in AIRBORNE, self.phase not in ("DONE", "WAIT_CLOSE", "HANDBACK"))
        elif self.tx is not None and hasattr(self.tx, "set_engaged"):
            # a stale command in the air repeats the last frame (RCTransmitter.set_engaged)
            self.tx.set_engaged(self.phase in AIRBORNE and self.phase not in ("DONE", "WAIT_CLOSE", "HANDBACK"))

    def _flight_log_class(self):
        """FlightLog, or its C++ form under --native-log on (stage 5: seqlib.native_log)."""
        if not getattr(self, "_log_native", False):
            return FlightLog
        from seqlib.native_log import NativeFlightLog
        return NativeFlightLog

    def _flight_law_class(self):
        """FlightLaw, or its C++ form under --native-ctl on (stage 3a: seqlib.native_ctl)."""
        if not getattr(self, "_ctl_native", False):
            return FlightLaw
        from seqlib.native_ctl import NativeFlightLaw
        return NativeFlightLaw

    def _estimator_class(self):
        """Estimator, or its C++ form under --native-est on (stage 2c: seqlib.native_est)."""
        if getattr(self.a, "native_est", "off") != "on":
            return Estimator
        from seqlib.native_est import NativeEstimator
        return NativeEstimator

    def _link_class(self):
        """The FC link's class: msp.MSPLink, or the C++ driver under --native-fc on."""
        if not self._fc_native:
            return MSPLink
        from fc_link_native import NativeMSPLink
        return NativeMSPLink

    def _tx_class(self):
        if not self._fc_native:
            return RCTransmitter
        from fc_link_native import NativeRCTransmitter
        return NativeRCTransmitter

    def stall_guard(self):
        """If the control loop stops while airborne, stream a level frame at the last commanded
        throttle instead of letting RCTransmitter's own timeout drop the throttle at altitude."""
        a = self.a
        gen = self._control_gen
        while gen == self._control_gen and self.phase not in ("DONE", "WAIT_CLOSE", "HANDBACK"):
            time.sleep(0.05)
            if self.phase in AIRBORNE and mono() - self._tick_t > a.stall_s:
                try:
                    # the last commanded throttle, level sticks (2026-11-18: not a descent)
                    self.tx.set_control(0.0, 0.0, 0.0, getattr(self.tx, "last_throttle", 0.0) or max(a.idle_throttle, a.hover_throttle - 0.05))
                except Exception:
                    pass
                self.warn_once("stall", "control loop stalled: streaming level at the last throttle")

    def start_stream(self):
        a = self.a
        self.tx = self._tx_class()(self.link, rate_hz=a.rc_hz, max_throttle=a.max_throttle,
                                   command_timeout_s=a.cmd_timeout_s)
        self._guard_sync()
        self.tx.set_control(0.0, 0.0, 0.0, 0.0)
        self.tx.start()
        self.tx.wait_until_streaming(timeout=2.0)
        self.log.event("info", f"RC stream started at {a.rc_hz:.0f} Hz (idle frame; ARM is never sent high)")

    def stop_stream(self, why):
        if self.tx is None:
            return
        try:
            self.tx.close(disarm_hold_s=0.0)
        except Exception as e:
            self.log.event("warn", f"stopping the RC stream: {e!r}")
        self.log.event("info", f"RC stream stopped: {why} ({self.tx.frames_sent} frames)")
        self.tx = None

    def open_run(self, name):
        a = self.a
        t_from = self.t_armed - a.preroll_s
        if self.est is not None:
            with self.est.lock:     # --native-est queues the IMU: every sample so far published before the ring is counted
                pass
        run_dir, n, span = self.log.open(name, t_from)
        if self.camera is not None:
            try:
                self.camera.attach_writer(run_dir, t_from)
            except Exception as e:
                self.log.event("camera_error", f"run video not started: {e!r}")
        self.log.event("logging_started", f"{run_dir}: pre-roll {n} records over {span:.1f} s")
        for name_, hard, good, d in self.verdict:
            self.log.event("verdict_at_arm", f"{'PASS' if good else ('FAIL' if hard else 'WARN')} {name_}: {d}")

    def close_run(self):
        video = None
        if self.camera is not None:
            try:
                w = self.camera.detach_writer()
                if w is not None:
                    video = {"frames": w.frames, "preroll_frames": w.preroll_frames,
                             "first_frame": w.first_frame, "errors": w.errors, "bytes": w.size_bytes(),
                             # file time + t0_mono_s = capture time (camera_stamps.py maps by it)
                             "t0_mono_s": None if w.t0_pts is None else self.camera.t_mono_of_pts(w.t0_pts)}
            except Exception as e:
                self.log.event("camera_error", f"closing the run video: {e!r}")
        if self.est is not None:
            with self.est.lock:     # --native-est: the queued samples' records into this run, not the next ring
                pass
        self.log.event("logging_stopped", self.end_reason or "")
        meta = {"clock_note": "no RTC on the board: wall-clock times restart every boot; t_mono is real",
                "args": {k: v for k, v in vars(self.a).items()
                         if k not in ("camera_cfg", "config_provenance", "params_snapshot",
                                      "params_provenance")},
                # where each setting came from, and EVERY parameter with its value and its
                # source: the record of what this run was actually asked to do
                "config_provenance": getattr(self.a, "config_provenance", {}),
                "params_provenance": getattr(self.a, "params_provenance", {}),
                "params_snapshot": getattr(self.a, "params_snapshot", {}),
                "verdict": self.verdict, "engaged": self.engaged, "handback": self.handback,
                "killed": self.killed, "land_reason": self.land_reason, "end_reason": self.end_reason,
                "armed_s": (self.t_disarmed or mono()) - self.t_armed if self.t_armed else None,
                "boxes": self.boxes, "have_baro": self.have_baro, "override_config": self.override_cfg,
                "video": video, "camera_pitch": self.pad_pitch,
                "provenance": getattr(self, "provenance", None),
                "poller": {"ticks": self.poller.ticks, "timeouts": self.poller.timeouts, "imu": self.poller.imu_n},
                "estimator_predict_max_ms": self.est.max_predict_ms if self.est else None}
        res = self.log.close(meta)
        if res is not None:
            run_dir, stats = res
            meta["run_dir"] = run_dir
            self.flights.append(meta)
            print(f"run saved: {run_dir} ({stats['accepted_records']} records, "
                  f"dropped {stats['dropped_records'] or 0})", flush=True)

    def flight(self):
        """One flight: PREFLIGHT until ready, then the pilot's arm and engage, until the run
        is closed. Returns False when the session should end."""
        a = self.a
        self._begin_flight()
        self._last_ready = None
        self._verdict_ok = {}
        while True:
            self.set_phase("PREFLIGHT")
            while True:
                if self.stop_requested or self.poller.error is not None:
                    return False
                armed_now = bool(self.armed())
                if armed_now and a.law != "level":
                    self.manual()                        # the position law needs the at-rest seed
                    return True
                ready = self.preflight_pass(armed=armed_now)
                if ready:
                    break
                if armed_now and self.armed():
                    self._armed_waits = getattr(self, "_armed_waits", 0) + 1
                    self.warn_once("armed_not_ready", "armed before the verdict passed: waiting for it "
                                                      "(override does nothing until then: throttle minimum)")
                else:
                    self._armed_waits = 0
                if self.camera is not None:
                    self.camera.poll_bus()
                time.sleep(a.preflight_every_s)
            again = self.control()
            if not again:
                return self.poller.error is None and not self.stop_requested

    def _begin_flight(self):
        """A flight's own objects, before its PREFLIGHT: the sequencer's state reset, a fresh
        estimator, the laws, and for --law course the race path and the yaw plan (refused here,
        on the pad, when the plan does not fit)."""
        a = self.a
        self._reset_flight()
        self.est = self._estimator_class()(ImuAxes(a.imu_axes), math.radians(a.spawn_yaw_deg), self.log,
                                           accel_scale=a.accel_scale, sigma_wb0=a.sigma_wb0)
        self.law = self._flight_law_class()(a, self.rates)
        self.baro = BaroFilter(a.baro_alpha, a.baro_beta)
        if a.law in ("hover", "course") and a.hover_throttle is not None and self.hover is None:
            self.hover = self._hover_law()
        if a.law == "course" and self.course_race is None:
            import course_path
            self.course_race = course_path.race_path(a.course_knots)
            import geo_tracker                       # noqa: F401  (registers the yaw sources)
            from aigp.registry import YAW_SOURCES
            plan_file = getattr(YAW_SOURCES.get(a.course_yaw), "plan_file", None)   # plan, plan_occl
            if plan_file:
                # Load it HERE, not at COURSE entry: a missing or short plan must refuse
                # on the pad, not raise after takeoff with the drone in the air.
                import yaw_plan
                plan_file = a.yaw_plan or yaw_plan.plan_path(plan_file, a.course_knots)
                self.yaw_plan = yaw_plan.load(plan_file)
                # The span check below only catches a plan that is too SHORT: a plan cut for
                # a longer spline would pass it and point the camera by the wrong arc length.
                if self.yaw_plan.knots != a.course_knots:
                    raise SystemExit(f"--course-yaw {a.course_yaw}: {os.path.basename(plan_file)} was planned on the "
                                     f"{self.yaw_plan.knots!r} spline and --course-knots is {a.course_knots!r}")
                # How far along the race spline the tracker can read: CoursePath.s_end
                # minus s_race0, which is race-relative and so known before the hover
                # point is. NOT race.length, which carries the 3 m run-out extension.
                # The SAME computation the flight uses, on a throwaway path at the
                # pad (course_fence_box already does this at parse time). The old
                # check used a race-relative span of its own and ran before
                # enter_course shortened the path, so it was always the looser one.
                span = course_path.CoursePath(
                    np.array([0.0, 0.0, -a.hover_alt]), self.course_race,
                    stop_past_m=a.course_stop_past_m,
                    stop_after_gate=a.course_stop_after_gate or None).race_span()
                if self.yaw_plan._s[-1] + 1.0 < span:
                    raise SystemExit(f"--course-yaw plan: the plan covers "
                                     f"{self.yaw_plan._s[-1]:.1f} m of race path but this one is "
                                     f"{span:.1f} m. Regenerate it: "
                                     f"python3 flight_client/yaw_plan.py --write --knots {a.course_knots}")
                self.log.event("info", f"yaw plan {os.path.basename(plan_file)}: {len(self.yaw_plan._s)} stations over "
                                       f"{self.yaw_plan._s[-1]:.1f} m of the {a.course_knots} spline, planned at "
                                       f"{self.yaw_plan.v_ref_mps:g} m/s and "
                                       f"{self.yaw_plan.rate_dps:g} deg/s")

    def manual(self):
        """The pilot armed before the verdict passed: log the flight, never engage."""
        a = self.a
        self.t_armed = mono()
        self.set_phase("MANUAL", "armed before the verdict passed: logged, never engaged")
        self.open_run("manual")
        while True:
            time.sleep(0.05)
            if self.stop_requested or self.poller.error is not None:
                self.end_reason = "stopped" if self.stop_requested else f"link lost: {self.poller.error!r}"
                break
            if self.armed() is False:
                self.t_disarmed = self.t_disarmed or mono()
                if mono() - self.t_disarmed >= a.stop_delay_s:
                    self.end_reason = "pilot disarmed"
                    break
            else:
                self.t_disarmed = None
        self.close_run()

    def control(self):
        """From WAIT_ARM to the closed run. Returns True to go back to PREFLIGHT (the drone
        moved or a re-check failed before the arm), False when the flight is over."""
        a = self.a
        dt_nom = 1.0 / a.loop_hz
        t_next = t_prev = mono()
        if self.tx is None and a.walk <= 0:
            self.log.event("FAIL", "no RC stream")
            return False
        self.set_phase("WAIT_ARM", "ready: the pilot arms on the transmitter")
        if a.walk <= 0:                      # the guard's only job is what it streams, and a walk streams nothing
            self._start_stall_guard()

        with KeyPoller() as keys:
            while self.phase != "DONE":
                now = mono()
                self._tick_t = now
                if self._fc_native and self.tx is not None:
                    self.tx.beat(now)
                dt = max(1e-3, min(now - t_prev, 0.1))
                t_prev = now
                in_phase = now - self.t_phase
                dry = a.dry_run

                # ---- inputs -------------------------------------------
                armed = self.armed()
                ov = self.override_on()
                att = self.poller.last.get("attitude")
                roll_deg = att[1]["roll_deg"] if att else 0.0
                pitch_deg = att[1]["pitch_deg"] if att else 0.0
                tilt = max(abs(roll_deg), abs(pitch_deg)) if att else None
                att_age = self.poller.age("attitude", now)
                # telemetry stale: the FC's attitude or the IMU older than --stall-s while flying (not a dry run)
                imu_age = self.poller.age("imu", now)
                att_stale = att_age is not None and att_age > a.stall_s
                imu_stale = imu_age is not None and imu_age > a.stall_s
                tele_stale = self.phase in AIRBORNE and not dry and (att_stale or imu_stale)
                p, v, eul, sig_p = self.est.pose()
                z_up, vz_up = self.z_up()
                self._poll_gate(now)
                bat = self.poller.last.get("battery")
                bat_low = bool(bat and bat[1]["voltage_v"] and self.cells
                               and bat[1]["voltage_v"] / self.cells < a.min_cell_v)
                # the pad ZUPT (Estimator.on_pad, eskf15.update_zupt): armed with the motors
                # running, in ARMED_IDLE or RAMP, and the FC's throttle -- the pilot's stick
                # with override off, ours with it on -- under the liftoff value, so nothing can
                # be flying it. Off from TAKEOFF (the throttle goes past liftoff there), in a
                # handback, and in a dry run (a hand may lift it). Run 0023: vz -0.25 m/s at
                # liftoff after 8 s armed on the pad with the rest detector defeated
                fc_thr = self.fc_throttle()
                self.est.on_pad = bool(self.phase in ("ARMED_IDLE", "RAMP") and armed and not dry
                                       and fc_thr is not None and fc_thr < a.liftoff_throttle + 0.02)

                # ---- keyboard (foreground bench runs only) -------------
                k = keys.poll()
                if k in ("k", "K", " "):
                    self.kill("operator kill key")
                elif k in ("l", "L"):
                    self.request_land("operator land key")

                # ---- session and pilot --------------------------------
                # 2026-11-18 (owner): a serial or MSP error never ends a flight. The link reopens and
                # keeps polling (Poller._reconnect); here it is a loud, rate-limited ERROR while it lasts
                if self.poller.link_error is not None and self.phase not in ("WAIT_CLOSE",):
                    self.error_rate("poller_error", f"serial link error (reconnecting, flying on): "
                                                    f"{self.poller.link_error!r}", now)
                if armed and self.t_armed is None:
                    self.t_armed = now
                if self.stop_requested and self.phase in ("WAIT_ARM", "WATCH", "ARMED_IDLE", "RAMP", "WAIT_DISARM",
                                                          "HANDBACK"):
                    self.end_reason = "stop requested"
                    self.thr = 0.0
                    self.t_disarmed = now
                    self.set_phase("WAIT_CLOSE", "stop requested")
                elif self.stop_requested:
                    self.request_land("stop requested")
                if (self.phase in ENGAGED + ("ARMED_IDLE", "WAIT_DISARM", "HANDBACK") and armed is False
                        and not a.bench):
                    self.end_reason = self.end_reason or f"pilot disarmed in {self.phase}"
                    self.thr = 0.0
                    self.t_disarmed = now
                    self.set_phase("WAIT_CLOSE", "pilot disarmed")
                if (self.phase in ENGAGED + ("WAIT_DISARM",) and self.engaged
                        and not a.no_override_check and ov is False):
                    self.handback = True
                    self.log.event("handback", f"override switch off in {self.phase}: the pilot has the sticks")
                    self.set_phase("HANDBACK", "override off: the pilot has the sticks; the stream keeps a gentle "
                                               "descent ready in case override comes back on")

                # ---- watchdogs while engaged ---------------------------
                if self.phase in AIRBORNE:
                    if a.fc_mode == "angle" and not dry and ov:
                        mnow = self.modes_active()
                        if mnow is not None and "ANGLE" not in mnow:
                            self.request_land(f"ANGLE mode lost (modes {mnow})")
                    # the tilt is the FC's attitude: never judged on a stale one
                    over = self.tilt_exceeded(tilt, now, att_stale)
                    if over is not None:
                        self.kill(f"tilt {over[0]:.0f} deg > {a.max_tilt_deg}" + (
                            f" for {over[1]:.2f} s" if a.max_tilt_persist_s > 0.0 else ""))
                    if self.t_flying is not None and now - self.t_flying > a.max_flight_s:
                        self.request_land(f"max flight time {a.max_flight_s:.0f} s")
                    if a.law in ("hover", "course") and not (np.all(np.isfinite(p)) and np.all(np.isfinite(v))):
                        self.kill("estimate is NaN")
                    elif dry:
                        # The fences never land a dry run (the throttle is at idle: nothing to
                        # land), but a bench run carried by hand is exactly where a fence is
                        # walked into on purpose -- 0136-0138 landed on fence_xy 0.7 with the
                        # airframe 0.68 m north. So the same rules say, once per excursion,
                        # what they WOULD have done, and when the estimate is back inside.
                        self._fence_dry(p, z_up)
                    elif not imu_stale:        # the fence, ceiling, cap and corridor judge a pose that is not frozen
                        if z_up > a.fence_up:
                            self.request_land(f"above the ceiling: z_up {z_up:.2f} m > --fence-up {a.fence_up}")
                        if a.ceiling_margin_m > 0 and z_up > self.z_ref_up + a.ceiling_margin_m and self.phase != "LAND":
                            self.request_land(f"{z_up - self.z_ref_up:.2f} m above the reference "
                                              f"(> --ceiling-margin-m {a.ceiling_margin_m})")
                        if a.law == "hover":
                            # The IMU-only ESKF drifts within seconds: these rules only make sense
                            # for the position law. The level law never uses p or v, and a false
                            # --v-cap kill would cut the throttle in the air.
                            over = self.v_cap_exceeded(np.linalg.norm(v), now)
                            if over is not None:
                                self.kill(f"estimated speed {over[0]:.1f} m/s > cap {over[1]:.1f} "
                                          f"for {over[2]:.2f} s")
                            if abs(p[0]) > a.fence_xy or abs(p[1]) > a.fence_xy:
                                self.request_land(f"outside the fence: p {np.round(p, 1).tolist()}")
                            if a.sigma_p_max > 0 and sig_p > a.sigma_p_max:
                                self.request_land(f"position 1-sigma {sig_p:.1f} m")
                        elif a.law == "course":
                            # The estimate is what is doubted here, so these land level where it
                            # is rather than cut the throttle. A wrong-gate fix moves the estimate
                            # off the path and trips the corridor on the next tick.
                            st = self.course_state if self.phase == "COURSE" else None
                            over = self.v_cap_exceeded(np.linalg.norm(v), now)
                            if over is not None:
                                self.request_land(f"estimated speed {over[0]:.1f} m/s > cap "
                                                  f"{over[1]:.1f} for {over[2]:.2f} s")
                            n0, n1, e0, e1, _ = a.fence_box
                            if not (n0 <= p[0] <= n1 and e0 <= p[1] <= e1):
                                self.request_land(f"outside the fence box (N {n0:.1f}..{n1:.1f}, E {e0:.1f}..{e1:.1f}): "
                                                  f"p {np.round(p, 1).tolist()}")
                            if a.sigma_p_max > 0 and sig_p > a.sigma_p_max:
                                self.request_land(f"position 1-sigma {sig_p:.1f} m")
                            # not while holding on a lost track: the tracker is not stepped, so
                            # st is the tick it was lost on (the fence box and the cap still apply)
                            if st is not None and self._hold is None and st["cross_track"] > a.course_corridor_m:
                                self.request_land(f"{st['cross_track']:.1f} m off the path "
                                                  f"(> --course-corridor-m {a.course_corridor_m})")

                # the hover throttle at the battery's voltage, for every law that flies this tick
                # Handed to step() per tick by whichever law flies. It used to be
                # WRITTEN onto the hover controller's gains object from here every
                # tick -- the sequence reaching into a controller because it knew
                # something (the pack has sagged) that the controller did not.
                self.u_hover = self.hover_throttle_now(now)

                # ---- stale telemetry (owner 2026-11-18) ---------------
                if tele_stale and not self.telemetry_stale:
                    self.telemetry_stale = True
                    self._telemetry_stale_t0 = now
                    self.telemetry_stalls += 1
                elif not tele_stale and self.telemetry_stale:
                    self.telemetry_stale = False
                    self.log.event("info", f"telemetry back after {now - self._telemetry_stale_t0:.2f} s "
                                           f"(stall {self.telemetry_stalls}): the {self.phase} law resumes")

                # ---- phase logic --------------------------------------
                controlled = False
                if tele_stale:
                    # no law flies on a frozen estimate: level sticks at the hover throttle (the FC's own ANGLE
                    # mode levels it), never a land, a kill or ARM low. The phase clock goes on; the references wait.
                    self.telemetry_stale_ticks += 1
                    self.thr = self.u_hover
                    self.error_rate("telemetry_stale",
                                    f"FC telemetry stale in {self.phase} (attitude "
                                    f"{'-' if att_age is None else format(att_age, '.2f')} s, imu "
                                    f"{'-' if imu_age is None else format(imu_age, '.2f')} s > --stall-s {a.stall_s:g}): "
                                    f"holding level at the hover throttle {self.u_hover:.3f}; stall "
                                    f"{self.telemetry_stalls}, {self.telemetry_stale_ticks} ticks", now)
                elif self.phase == "WAIT_ARM":
                    self.thr = 0.0
                    mot = self.est.motion(0.5)
                    if a.watch > 0:
                        # no pilot, no law: the stack runs a.watch s and the run closes. t_armed
                        # marks the run's start, as for the bench run; the ESKF stays disarmed
                        # (the pad's start pose from the gate and the at-rest updates run)
                        self.t_armed = now
                        self.alt0 = self._alt_now()
                        self.baro.reset(0.0)
                        self.open_run("walk" if a.walk > 0 else "watch")
                        self.log.event("engage", (f"walk: carry the drone through the course, at most {a.walk:g} s (FC disarmed, "
                                                  "no RC stream, no map)") if a.walk > 0 else
                                                 (f"watch: the whole stack for {a.watch:g} s without the pilot "
                                                  "(FC disarmed, ARM never sent, throttle idle, no flight law)"))
                        self.set_phase("WATCH", f"no pilot, no arm: {a.watch:g} s")
                        self.start_gate(now)
                    elif a.bench:
                        # no pilot: engage now, disarmed. t_armed marks the run's start so the
                        # close-out (WAIT_CLOSE) treats it as a flight that ended
                        self.t_armed = now
                        self.alt0 = self._alt_now()
                        self.baro.reset(0.0)
                        self.open_run("bench")
                        self.engaged = True
                        self.log.event("engage", "bench: engaged without the pilot (FC disarmed, throttle at idle, "
                                                 "ARM never sent)")
                        self.set_phase("RAMP", "bench: engaged without the pilot")
                        if a.gate_source != "none":
                            self.start_gate(now)
                    elif armed:
                        self.alt0 = self._alt_now()
                        self.baro.reset(0.0)
                        self._override_seen_off = ov is False
                        self.open_run("auto")
                        self.set_phase("ARMED_IDLE", "armed by the pilot; the override switch engages"
                                       + ("" if self._override_seen_off else " (flip it off, then on)")
                                       + ("" if dry else "; the ESKF's ZUPT runs on the pad until TAKEOFF"))
                    else:
                        if mot is not None and (mot[0] > a.moved_dps or mot[1] > a.moved_mps2):
                            # a note, not a reset (2026-09-18): the at-rest updates re-level the
                            # filter once it is still again, and the map start pose comes from
                            # gate 1 after engage, not from where the drone stood at the seed
                            self.warn_once("moved_before_arm", f"moved before the arm (|w| {mot[0]:.1f} deg/s, "
                                                               f"|a|-g {mot[1]:.2f} m/s2); staying in WAIT_ARM")
                        if (tilt is not None and tilt > a.level_tol_deg) or bat_low:
                            self.log.event("info", "tilted or battery low before the arm: back to PREFLIGHT")
                            return True
                elif self.phase == "ARMED_IDLE":
                    self.thr = a.idle_throttle
                    if ov is False:
                        self._override_seen_off = True
                        self._engage_t = None
                    elif ov and self._override_seen_off:
                        self._engage_t = self._engage_t or now
                        held = now - self._engage_t
                        echo_ok, echo = self.rc_echo()
                        pad = abs(z_up) < a.pad_tol_m
                        level = tilt is not None and tilt <= a.level_tol_deg
                        modes_now = self.modes_active() or []
                        angle_ok = a.fc_mode != "angle" or "ANGLE" in modes_now
                        if held >= a.engage_hold_s and echo_ok and pad and level and angle_ok and not bat_low:
                            self.engaged = True
                            self.alt0 = self._alt_now()
                            self.baro.reset(0.0)
                            self.log.event("engage", f"override on for {held:.2f} s; {echo}; z_up {z_up:.2f} m")
                            self.set_phase("RAMP", "engaged by the pilot's override switch")
                            if a.gate_source != "none":
                                self.start_gate(now)        # the gate into the ESKF from the pad, before the ramp lifts it
                        elif held >= a.engage_hold_s + 1.0:
                            why = [w for w, bad in ((echo, not echo_ok), (f"z_up {z_up:.2f} m, not on the pad", not pad),
                                                    (f"tilt {tilt}", not level), ("battery low", bat_low),
                                                    (f"ANGLE not active (modes {modes_now})", not angle_ok)) if bad]
                            self.log.event("FAIL", f"not engaging: {'; '.join(why)}. Flip override off and on to retry")
                            self._override_seen_off = False
                            self._engage_t = None
                elif self.phase == "RAMP":
                    # --camera-pitch pad: the ramp waits at idle, the drone still on the pad, until
                    # the pitch is measured (in the ramp's last second it starts to lift: 0092);
                    # on the map (gate 1) or the single gate (the box)
                    pitch_wait = (self.mapfuse is not None or self.anchor is not None) and self._pitch is None
                    if pitch_wait:
                        self._ramp_hold = in_phase
                    f = min(1.0, (in_phase - self._ramp_hold) / max(a.ramp_s, 1e-3))
                    self.thr = a.idle_throttle + f * (a.liftoff_throttle - a.idle_throttle)
                    if dry:
                        self.thr = min(self.thr, a.idle_throttle)
                    no_pose = (self.mapfuse is not None and a.gate_map_init_gate and not a.no_start_pose_check
                               and self._map_init is None)
                    pg = self._pitch_gate
                    if self._start_refused:
                        self.cut(f"START POSE CHECK FAILED, NOT TAKING OFF: {self._start_refused}")
                    elif pitch_wait and now - self._pitch_t0 > a.gate_acquire_s:
                        n = len(self._pitch_ds)
                        if a.no_start_pose_check:
                            self._pitch = 0.0
                            self.banner("WARN", [f"no camera pitch from {pg} within "
                                                 f"{a.gate_acquire_s:.0f} s ({n} of {a.pad_pitch_frames} frames) -- "
                                                 "check OVERRIDDEN (`--no-start-pose-check`): the file's tilt"])
                        else:
                            self.banner("FAIL", [f"no camera pitch from {pg} within "
                                                 f"{a.gate_acquire_s:.0f} s ({n} of {a.pad_pitch_frames} frames) -- NOT TAKING OFF",
                                                 f"{pg} was not seen cleanly from the pad: placement, light, camera",
                                                 "pilot: DISARM.  clear the view of the gate or move the drone, then arm again"])
                            self.cut(f"NO CAMERA PITCH from {pg}: not taking off")
                    elif pitch_wait:
                        self.warn_once("pitch_wait", f"holding the idle: measuring the camera pitch on {pg} "
                                                     f"({a.pad_pitch_frames} frames)")
                    elif f >= 1.0 and no_pose and now - self._map_t0 > a.gate_acquire_s:
                        self.banner("FAIL", [f"no start pose from gate {a.gate_map_init_gate} within {a.gate_acquire_s:.0f} s "
                                             "-- NOT TAKING OFF",
                                             f"gate {a.gate_map_init_gate} was never seen cleanly from the pad: placement, light, camera",
                                             "pilot: DISARM.  clear the view of the gate or move the drone, then arm again"])
                        self.cut(f"NO START POSE from gate {a.gate_map_init_gate}: not taking off")
                    elif f >= 1.0 and no_pose:
                        self.warn_once("pose_wait", f"ramp complete; waiting for the start pose from gate {a.gate_map_init_gate}")
                    elif f >= 1.0 and self.anchor is not None and not self.anchor.latched:
                        # a gate source runs: no takeoff on an uncorrected ESKF. Hold the ramp's
                        # top until the landmark latches (0.4 s with the gate in frame), give
                        # up on the pad after --gate-acquire-s.
                        self.warn_once("gate_wait", "ramp complete; waiting for the gate to latch before the takeoff")
                        if self.anchor.hold_mode(now) == "land":
                            self.cut(f"gate not latched within {a.gate_acquire_s:.0f} s of engage "
                                     f"({self.anchor.n_offered} sightings offered): not taking off")
                    elif f >= 1.0 and self.mapfuse is not None and self.mapfuse.n_accepted < a.gate_latch_k:
                        # the map analogue: no takeoff until the ESKF has taken --gate-latch-k fixes on the pad
                        self.warn_once("gate_wait", f"ramp complete; waiting for {a.gate_latch_k} map fixes before the takeoff")
                        if now - self._map_t0 > a.gate_acquire_s:
                            self.cut(f"only {self.mapfuse.n_accepted} map fixes within {a.gate_acquire_s:.0f} s of engage "
                                     f"({self.mapfuse.n_offered} sightings offered): not taking off")
                    elif f >= 1.0:
                        z_up, vz_up = self.z_up()
                        self.enter_takeoff(now, z_up)
                elif self.phase == "TAKEOFF":
                    controlled = True
                    if not self.est.e.armed and (z_up > a.liftoff_m or vz_up > a.liftoff_mps):
                        self.est.set_armed()     # levelling closed: from here the specific force is thrust
                        if self.mapfuse is not None and self._map_init is None and a.gate_map_init_gate:
                            with self.est.lock:
                                self.mapfuse.start_lost(self.est.e)
                            self._map_init = dict(gate="lost")
                            self.log.event("map_init", f"no clean sighting of gate {a.gate_map_init_gate} on the pad: "
                                                       "started LOST, the relocaliser places it")
                        self.log.event("liftoff", f"z_up {z_up:.2f} m, vz {vz_up:.2f} m/s, throttle {self.thr:.2f}")
                    self.z_ref_up = min(a.hover_alt, self.z_ref_up + a.climb_mps * dt)
                    err_z = self.z_ref_up - z_up
                    climb_t = a.hover_alt / max(a.climb_mps, 1e-3)
                    at_top = self.z_ref_up >= a.hover_alt
                    if dry and in_phase > climb_t + 1.0:
                        self.set_phase("HOVER")
                    elif not dry and at_top and abs(err_z) < 0.15 and abs(vz_up) < 0.2:
                        self.set_phase("HOVER")
                    elif at_top and in_phase > climb_t + a.takeoff_timeout_s:
                        if not dry and z_up < a.touchdown_m:
                            self.cut(f"no liftoff: z_up {z_up:.2f} m at throttle {self.thr:.2f} after "
                                     f"{in_phase:.0f} s (hover guess {a.hover_throttle:.2f} too low?)")
                        else:
                            self.warn_once("takeoff_slow", f"hover height not reached (err {err_z:.2f} m); holding anyway")
                            self.set_phase("HOVER")
                    if not dry and err_z < -1.0:
                        self.request_land(f"takeoff overshoot: {-err_z:.2f} m above the reference")
                    elif not dry and err_z > 1.0 and z_up > 0.3 and in_phase > 2.0:
                        self.request_land(f"takeoff tracking error {err_z:.2f} m")
                elif self.phase == "HOVER":
                    controlled = True
                    self.z_ref_up = self.hover_ref(now, dt)
                    self.ff = (np.zeros(2), np.zeros(2))
                    still = abs(vz_up) < 0.2 and np.linalg.norm(v[:2]) < 0.3
                    self._still_t = (self._still_t or now) if still else None
                    settled = in_phase >= a.hover_s and (dry or (self._still_t and now - self._still_t > 0.5))
                    timed_out = in_phase >= a.hover_s + a.hover_timeout_s
                    if (settled or timed_out) and a.law == "course" and self.tracker is None:
                        self.enter_course()
                    elif (settled or timed_out) and self.hover is not None and a.gate_hold_m > 0 \
                            and not self.gate_done:
                        self.enter_gate_hold(now)
                    elif (settled or timed_out) and self.hover is not None and a.circle_radius > 0 \
                            and not self.circle_done:
                        self.enter_circle()
                    elif (settled or timed_out) and self.hover is not None and a.sysid_arm \
                            and not self.sysid_done:
                        self.enter_sysid()
                    elif settled:
                        self.set_phase("LAND", "hover complete")
                    elif timed_out:
                        self.set_phase("LAND", "hover never settled; landing anyway")
                elif self.phase == "COURSE":
                    controlled = True
                    st = self.course_state
                    # --course-lost hold (2026-09-22): a lost track stops and sweeps the camera
                    # instead of dead-reckoning on until the corridor or the fence lands it
                    if a.course_lost == "hold" and self.mapfuse is not None and st is not None and not dry:
                        lost = self.mapfuse.lost_s(now)
                        if self._hold is None:
                            if not st["done"] and lost > a.course_lost_after_s:
                                self._enter_hold(now, p, z_up, eul, st, lost)
                        else:
                            held = now - self._hold["t0"]
                            fresh = [t_ for t_ in self._hold["fix_t"] if now - t_ <= 1.0]
                            if len(fresh) >= a.course_lost_resume_k:
                                self._leave_hold(now, p, eul, len(fresh))
                            elif held > a.course_lost_max_s:
                                self.request_land(f"lost {held:.0f} s: no map fix for {lost:.0f} s while holding at "
                                                  f"s {self._hold['s']:.1f} m (--course-lost-max-s {a.course_lost_max_s:g})")
                    # 2026-11-18 (owner): lost fixes never end a flight on their own. The course law flies
                    # on the estimate; this reports, loudly and rate-limited, while no fix is accepted.
                    if (a.course_lost_land_s <= 0 and self._hold is None and self.mapfuse is not None
                            and st is not None and not dry and self.mapfuse.lost_s(now) > a.course_lost_after_s):
                        self.error_rate("course_lost", f"no accepted map fix for {self.mapfuse.lost_s(now):.0f} s in "
                                                       f"COURSE at s {st['s']:.1f} m: flying the course on the estimate", now)
                    # --course-lost-land-s (2026-09-22, opt-in since 2026-11-18, 0 = off): a lost track
                    # in COURSE lands after this long without an accepted fix. Until 09-22 nothing acted
                    # on it here (the 3 s rule in _poll_map is for the phases before the course, and a
                    # lost fusion fuses nothing more).
                    if (a.course_lost_land_s > 0 and self._hold is None and self.mapfuse is not None
                            and st is not None and not dry and self.mapfuse.lost_s(now) > a.course_lost_land_s):
                        self.request_land(f"map fixes lost: no accepted sighting for {self.mapfuse.lost_s(now):.0f} s "
                                          f"in COURSE at s {st['s']:.1f} m (--course-lost-land-s {a.course_lost_land_s:g})")
                    if st is not None and self._hold is not None:
                        pass                                    # the hover law holds z_ref_up where it was lost
                    elif st is not None:
                        # from the Reference, which carries the heading with it --
                        # the altitude used to be pulled out of a loose x_d key
                        self.z_ref_up = st["ref"].z_up
                        if st["done"]:
                            # hold where it stopped, then descend from there
                            self.hover.reset(self.thr)
                            self.hover.set_reference(p[:2], self.attitude(eul)[2])
                            self.z_ref_up = z_up
                            self.ff = (np.zeros(2), np.zeros(2))
                            # Say which of the two this is. "course complete" meant
                            # only that the tracker reached its stop arc length --
                            # 0111 and 0112 were written up as gates flown on the
                            # strength of it, with `crossing` 0 in the log the whole
                            # time. The crossing count is the physical claim; s is not.
                            n_missed = int(getattr(getattr(self.tracker, "progress", None), "n_missed", 0) or 0)
                            self.set_phase("LAND", f"stop reached at s {st['s']:.1f} m, "
                                                   f"{st['crossing']} gate(s) counted "
                                                   + (f"({int(st['crossing']) - n_missed} seen, {n_missed} settled "
                                                      f"unseen by --course-progress resync) " if n_missed else "")
                                                   + f"({st['confidence']})")
                        elif in_phase > a.course_timeout_s:
                            self.request_land(f"course not complete after {in_phase:.0f} s")
                elif self.phase == "GATE_HOLD":
                    controlled = True
                    st = self.gate_state
                    if st is not None and st["phase"] == "HOLD" and self.t_gate_hold is None:
                        self.t_gate_hold = now
                        self.log.event("gate_hold", f"at the hold point; holding {a.gate_hold_s:.0f} s"
                                       + (" then the transit" if a.gate_transit_m > 0 else ""))
                    if st is not None and st["phase"] == "REHOVER" and st["arrived"] and self.t_gate_rehover is None:
                        self.t_gate_rehover = now
                        self.log.event("gate_rehover", f"at the re-hover point; holding {a.gate_rehover_s:.0f} s "
                                                       f"(hold error {st['hold_err']:.2f} m, anchor age {st['age']:.1f} s)")
                    held = self.t_gate_hold is not None and now - self.t_gate_hold >= a.gate_hold_s
                    if self.t_gate_rehover is not None and now - self.t_gate_rehover >= a.gate_rehover_s:
                        self.gate_done = True
                        self.ff = (np.zeros(2), np.zeros(2))
                        self.set_phase("LAND", "gate transit complete")
                    elif held and a.gate_transit_m <= 0:
                        self.gate_done = True
                        self.ff = (np.zeros(2), np.zeros(2))
                        self.set_phase("LAND", "gate hold complete")
                    elif held and st["phase"] == "HOLD" and st["settled"]:
                        plan = self.gate.begin_transit(now)
                        if plan is None:
                            self.gate_done = True
                            self.request_land("gate transit: no plan (anchor not latched)")
                        else:
                            self.log.event("gate_transit", f"settled (error {st['hold_err']:.2f} m); through the opening to "
                                                           f"N {plan['p_exit'][0]:.2f} E {plan['p_exit'][1]:.2f} at "
                                                           f"{a.gate_transit_mps:.2f} m/s ({plan['t_transit']:.1f} s), turn "
                                                           f"{a.gate_turn_deg:+.0f} deg ({plan['t_turn']:.1f} s), re-hover at "
                                                           f"N {plan['p_rehover'][0]:.2f} E {plan['p_rehover'][1]:.2f} yaw "
                                                           f"{math.degrees(plan['yaw_rehover']):.0f} deg ({plan['t_rehover']:.1f} s); "
                                                           f"blind budget {plan['blind_s']:.1f} s")
                    elif held and st["phase"] == "HOLD" and now - self.t_gate_hold >= a.gate_hold_s + a.gate_settle_timeout_s:
                        self.gate_done = True
                        self.request_land(f"gate transit: the hold never settled (error {st['hold_err']:.2f} m "
                                          f"after {a.gate_settle_timeout_s:.0f} s more)")
                    elif in_phase > a.gate_timeout_s:
                        self.gate_done = True
                        self.request_land(f"gate hold not complete after {in_phase:.0f} s")
                elif self.phase == "CIRCLE":
                    controlled = True
                    self.z_ref_up = a.hover_alt
                    if a.circle_mode == "follow":
                        r = self.circle.update(dt, p[:2], v[:2])
                    else:
                        r = self.circle.at(in_phase)
                        r["cross_track"] = float(np.linalg.norm(p[:2] - self.circle.centre)) - self.circle.R
                    self.circle_state = r
                    self.hover.set_reference(r["p_ref"], r["yaw_ref"])
                    self.ff = (r["v_ref"], r["a_ff"])
                    if r["done"]:
                        self.circle_done = True
                        self.ff = (np.zeros(2), np.zeros(2))
                        self.set_phase("HOVER", "circle complete")
                    elif in_phase > a.circle_timeout_x * self.circle.duration:
                        self.circle_done = True
                        self.request_land(f"circle not complete after {in_phase:.0f} s "
                                          f"({a.circle_timeout_x:g} x nominal): the drone is not progressing")
                elif self.phase == "SYSID":
                    controlled = True
                    self.z_ref_up = a.hover_alt
                    r = self.sysid.at(in_phase)
                    self.hover.set_reference(r["p_ref"], r["yaw_ref"])
                    self.ff = (np.zeros(2), np.zeros(2))
                    if r["segment"] != self._sysid_seg and not r["done"]:
                        self._sysid_seg = r["segment"]
                        self.log.event("sysid_step", f"segment {r['segment'] + 1} of {self.sysid.n_segments}: reference "
                                                     f"{'OUT' if r['out'] else 'BACK'} to N {r['p_ref'][0]:.2f} "
                                                     f"E {r['p_ref'][1]:.2f}")
                    if r["done"]:
                        self.sysid_done = True
                        self.set_phase("HOVER", "sysid complete")
                    elif in_phase > 1.5 * self.sysid.duration:
                        self.sysid_done = True
                        self.request_land(f"sysid not complete after {in_phase:.0f} s")
                elif self.phase == "LAND":
                    controlled = True
                    self.z_ref_up = max(-0.5, self.z_ref_up - a.descent_mps * dt)
                    land_t = a.hover_alt / max(a.descent_mps, 1e-3)
                    touch = z_up < a.touchdown_m and self.z_ref_up < 0.3
                    self._touch_t = (self._touch_t or now) if touch else None
                    low = (not dry) and self.thr <= a.idle_throttle + 0.01
                    self._lowthr_t = (self._lowthr_t or now) if low else None
                    if dry and in_phase > land_t + 1.0:
                        self.cut("dry run landing timer")
                    elif self._touch_t and now - self._touch_t > 0.3:
                        self.cut("touchdown")
                    elif self._lowthr_t and now - self._lowthr_t > 0.5:
                        self.cut("throttle demand at idle")
                    elif self.z_ref_up <= -0.5 and z_up < a.touchdown_m + 0.20:
                        self.cut(f"descended past the pad height (z_up {z_up:.2f} m)")
                    elif self.z_ref_up <= -0.5 and in_phase > land_t + a.land_timeout_s:
                        self.cut(f"landing took {in_phase:.0f} s and z_up still reads {z_up:.2f} m")
                    elif self.z_ref_up <= -0.5:
                        self.warn_once("land_high", f"reference at the pad but z_up reads {z_up:.2f} m: "
                                                    "descending at the throttle floor until it is down")
                elif self.phase == "SETTLE":
                    self.thr = max(a.idle_throttle, self.thr - a.settle_rate * dt)
                    if self.thr <= a.idle_throttle + 1e-6:
                        self.set_phase("WAIT_DISARM", f"throttle down to idle at {a.settle_rate}/s")
                elif self.phase == "WATCH":
                    self.thr = 0.0
                    if a.walk > 0 and armed:      # this process cannot disarm it: say so loudly and stop recording
                        self.banner("FAIL", ["the FC reports ARMED during a walk", "pilot: disarm now"])
                        self.end_reason = self.end_reason or "the FC was armed during the walk"
                        self.t_disarmed = now
                        self.set_phase("WAIT_CLOSE", "walk: the FC armed")
                    elif in_phase >= a.watch:
                        self.end_reason = self.end_reason or f"watch complete ({a.watch:g} s)"
                        self.t_disarmed = now
                        self.set_phase("WAIT_CLOSE", "watch: the run is over")
                elif self.phase == "WAIT_DISARM":
                    self.thr = a.idle_throttle
                    if a.bench:
                        self.end_reason = self.end_reason or "bench run complete"
                        self.thr = 0.0
                        self.t_disarmed = now
                        self.set_phase("WAIT_CLOSE", "bench: the run is over")
                    elif in_phase > 10.0 and int(in_phase) % 10 == 0:
                        self.warn_once(f"wait_disarm_{int(in_phase)}", "still armed at throttle minimum: pilot, disarm")
                elif self.phase == "HANDBACK":
                    # Bumpless: the reference follows the pilot's height, and the frame is a gentle
                    # descent from there, so override back on (the FC holds whatever was last sent)
                    # starts a landing instead of freezing a stale throttle.
                    self.z_ref_up = z_up
                    if self.t_flying is None:
                        # never took off (a handback on the pad): the stream must carry idle, not a
                        # descent frame -- the FC applies the last frame the instant the switch returns
                        # (2026-09-22: the level law's ~0.21 spun the motors to hover on the pad)
                        self.thr = a.idle_throttle
                        if ov:
                            self.cut("override back on before the takeoff: staying down")
                    else:
                        self.thr = self.law.throttle(z_up, -a.descent_mps, z_up, vz_up, dt, integrate=False)
                        if ov:
                            # land from where the drone IS: the hover reference was still the pad's
                            # (set at enter_takeoff), so the descent pulled toward the start box
                            # (2026-09-22); and the stall guard exited on HANDBACK -- restart it
                            if self.hover is not None:
                                self.hover.reset(self.thr)
                                self.hover.set_reference(p[:2], self.attitude(eul)[2])
                                self.ff = (np.zeros(2), np.zeros(2))
                            self.log.event("engage", f"override back on after a handback: landing from here "
                                                     f"(N {p[0]:.2f} E {p[1]:.2f} z_up {z_up:.2f} m)")
                            self.land_reason = self.land_reason or "override back on after a handback"
                            self.set_phase("LAND", "override back on after a handback")
                            # after LAND, not before: started in HANDBACK the guard's thread saw the
                            # closed phase at once and exited, so this landing flew unguarded until
                            # 2026-09-26 (the C++ port's audit)
                            self._start_stall_guard()
                elif self.phase == "WAIT_CLOSE":
                    # With the link dead, `armed` is the last status it delivered and never
                    # changes: waiting for it to read false kept the run open for ever, so it was
                    # never closed and meta.json never written (tools/replay link_loss case,
                    # 2026-09-26). A dead link closes the run --stop-delay-s after the loss.
                    if armed and self.poller.error is None:
                        self.t_disarmed = None
                    elif self.t_disarmed is None:
                        self.t_disarmed = now
                    if self.t_armed is None:
                        self.set_phase("DONE", self.end_reason or "")
                    elif self.t_disarmed is not None and now - self.t_disarmed >= a.stop_delay_s:
                        self.close_run()
                        self.set_phase("DONE", self.end_reason or "")

                # ---- output -------------------------------------------
                sr = sp = sy = 0.0
                if controlled and not self.killed:
                    sr, sp, sy = self.command(now, dt, roll_deg, pitch_deg, z_up, vz_up)
                if dry:
                    self.thr = min(self.thr, a.idle_throttle)     # props off: never above idle
                thr_send = 0.0 if (self.killed or self.phase not in STREAMING) else self.thr
                if self.tx is not None:
                    try:
                        # a non-finite stick is replaced by its last valid value, never dropped
                        getattr(self.tx, "set_control_sane", self.tx.set_control)(sr, sp, sy, thr_send)
                    except Exception as e:   # 2026-11-18 (owner): count and warn, never kill; the transmitter holds the last frame
                        self.set_control_errors += 1
                        self.error_rate("set_control", f"set_control failed ({self.set_control_errors} so far, "
                                                       f"flying on): {e!r}", now)
                self.est.throttle_cmd = thr_send if armed else 0.0
                self.log.pub("cmd", ("phase", "stick_r", "stick_p", "stick_y", "throttle", "streaming", "override",
                                     "z_ref_up", "z_up", "vz_up", "px", "py", "pz", "sig_p", "tilt_deg", "armed",
                                     "u_hover", "v_bat"),
                             (self.phase, sr, sp, sy, thr_send, int(self.tx is not None), -1 if ov is None else int(ov),
                              self.z_ref_up, z_up, vz_up, *p, sig_p, -1.0 if tilt is None else tilt,
                              -1 if armed is None else int(armed), self.u_hover,
                              float("nan") if self.v_bat_f is None else self.v_bat_f), now)
                if self.camera is not None and self._loop_n % 50 == 0:
                    self.camera.poll_bus()

                self._loop_n += 1
                t_next += dt_nom
                slack = t_next - mono()
                if slack > 0:
                    time.sleep(slack)
                else:
                    t_next = mono()
        return False

    def hover_throttle_now(self, now):
        """The hover throttle for this tick: --hover-throttle scaled to the battery's loaded
        voltage (--hover-v-ref > 0; hover_controller.hover_throttle_at), else the constant.
        Only a voltage read in flight, 1 s after the throttle first reached the liftoff value,
        counts: on the pad the pack is unloaded and reads ~1.5 V high (Gollum 0090: 24.74 V
        resting, 23.19 V at hover), which would put the hover ~6 % low. Until then, and if
        the readings stop, the last value holds."""
        import hover_controller as hc
        a = self.a
        if a.hover_v_ref <= 0.0:
            return a.hover_throttle
        airborne = self.phase in ("TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", "LAND") and not a.dry_run
        if airborne and self._loaded_t is None and self.thr >= a.liftoff_throttle:
            self._loaded_t = now
        bat = self.poller.last.get("battery") if self.poller is not None else None
        if (bat is not None and bat[1]["voltage_v"] and bat[0] != self._v_bat_t
                and self._loaded_t is not None and bat[0] > self._loaded_t + 1.0):
            v, dt = float(bat[1]["voltage_v"]), (bat[0] - self._v_bat_t) if self._v_bat_t else 0.0
            self.v_bat_f = v if self.v_bat_f is None else self.v_bat_f + (v - self.v_bat_f) * min(1.0, dt / a.hover_v_tau_s)
            self._v_bat_t = bat[0]
        return hc.hover_throttle_at(self.v_bat_f, a.hover_throttle, a.hover_v_ref, a.hover_v_exp)

    def _alt_now(self):
        alt = self.poller.last.get("altitude")
        return alt[1]["alt_m"] if alt else 0.0

    def vz_ref(self):
        """Climb-rate reference for the current phase, m/s up."""
        a = self.a
        if self.phase == "TAKEOFF" and self.z_ref_up < a.hover_alt:
            return a.climb_mps
        if self.phase == "HOVER":
            return self._hover_vz
        return -a.descent_mps if self.phase == "LAND" else 0.0

    def hover_ref(self, now, dt):
        """HOVER's altitude reference this tick, m up. Without --hover-alt-steps it is
        --hover-alt, as it always was. With them, the profile: --hover-step-s at --hover-alt
        (where TAKEOFF left the reference), then each step in turn, the reference slewed
        there at --climb-mps / --descent-mps exactly as TAKEOFF and LAND slew theirs and
        held --hover-step-s once it arrives, round again from the first step after the
        last. vz_ref() carries the slew so the D term sees a ramp, not a step. Every
        move is logged as a `hover_step` event; `cmd.z_ref_up` has the reference each
        tick. No rule of the flight changes: the ceiling, the fence and --hover-s apply
        as before, and the steps are checked against the ceiling at parse time."""
        a = self.a
        steps = a.hover_alt_steps
        if not steps:
            self._hover_vz = 0.0
            return a.hover_alt
        tgt = a.hover_alt if self._step_i < 0 else steps[self._step_i % len(steps)]
        z = self.z_ref_up
        if z < tgt - 1e-9:
            z, self._hover_vz = min(tgt, z + a.climb_mps * dt), a.climb_mps
        elif z > tgt + 1e-9:
            z, self._hover_vz = max(tgt, z - a.descent_mps * dt), -a.descent_mps
        else:
            self._hover_vz = 0.0
        if abs(z - tgt) < 1e-9:
            if self._step_t is None:
                self._step_t = now
            elif now - self._step_t >= a.hover_step_s:
                self._step_i += 1
                self._step_t = None
                nxt = steps[self._step_i % len(steps)]
                self.log.event("hover_step", f"{tgt:.2f} -> {nxt:.2f} m, {'climb' if nxt > tgt else 'descent'} "
                                             f"{self._step_i + 1} of the profile {list(steps)} at "
                                             f"{a.climb_mps if nxt > tgt else a.descent_mps:g} m/s")
        return z

    def attitude(self, eul):
        """(roll, pitch, yaw) rad in FRD/NED from --att-source; `eul` is the ESKF's.

        The yaw is ALWAYS the ESKF's. The FC's yaw is its own gyro-integrated heading
        since boot (no compass): Frodo's read 166 deg on the pad in run 0006_bench while
        the ESKF, the gate landmark, the hold point and the position error all live in
        the frame that spawns with the nose at 0 deg. Rotating the position error into
        body tilt by the FC's yaw, or holding a yaw reference against it, would push and
        spin the wrong way. Only roll and pitch come from the FC under `fc`."""
        if self.a.att_source == "fc":
            att = self.poller.last.get("attitude")
            if att is not None:
                # Betaflight: roll right +, pitch nose-DOWN + -> FRD
                return (math.radians(att[1]["roll_deg"]), -math.radians(att[1]["pitch_deg"]), float(eul[2]))
        return tuple(float(x) for x in eul)

    def attitude_at(self, t):
        """`attitude` at time t: the FC's roll/pitch interpolated between the replies around
        t (the newest when t is past them), the yaw the ESKF's now. For a camera frame,
        whose normal is levelled with the attitude at its capture, not at hand-off."""
        eul = self.est.pose()[2]
        h = list(self.poller.att_hist)
        if self.a.att_source != "fc" or len(h) < 2 or t >= h[-1][0]:
            return self.attitude(eul)
        tt = [x[0] for x in h]
        roll = float(np.interp(t, tt, [x[1] for x in h]))
        pitch = float(np.interp(t, tt, [x[2] for x in h]))
        return (math.radians(roll), -math.radians(pitch), float(eul[2]))

    def fc_yaw_note(self):
        """One line for the log: the FC's heading against the ESKF's at this moment."""
        att = self.poller.last.get("attitude")
        yaw_e = math.degrees(float(self.est.pose()[2][2]))
        if att is None:
            return f"ESKF yaw {yaw_e:.1f} deg; no FC attitude"
        return (f"ESKF yaw {yaw_e:.1f} deg (the frame of the position, the gate and the hold); "
                f"FC yaw {att[1]['yaw_deg']:.0f} deg (its heading since boot, not used)")

    def v_cap(self):
        """The speed cap actually in force, m/s.

        An absolute floor (--v-cap), raised on the course to a multiple of the
        speed being flown (--v-cap-factor x --course-cruise). 3.0 against a
        1.8 m/s cruise was 1.67x, and 3 % over the fastest sample ever recorded
        (2.91 m/s, run 0134): a bar that tight is not measuring overspeed.
        """
        a = self.a
        cap = float(a.v_cap)
        if a.law == "course":
            cap = max(cap, float(a.v_cap_factor) * float(a.course_cruise))
        return cap

    def tilt_exceeded(self, tilt, now, stale=False):
        """(tilt, s held over the bar) when the FC's tilt has been over --max-tilt-deg for
        --max-tilt-persist-s, else None; no reading (None) leaves the timer as it is.

        One sample over the bar kills with --max-tilt-persist-s 0, every flight's. A racing
        simulator's run holds it over the bar first: the racing line peaks at 54 deg of
        max(|roll|, |pitch|) on the graph (diagnostics/2026-10-14_racing_line_timed_for_gollum), its
        profile kills at 70 held 0.1 s; Gollum's collision on run 0135 trips that 0.12 s after the
        flown kill.
        """
        if stale:                                   # 2026-11-18: never judged on a stale attitude; the persistence starts over
            self._tilt_over_since = None
            return None
        if tilt is None:
            return None
        if not tilt > self.a.max_tilt_deg:          # a NaN never kills, as before
            self._tilt_over_since = None
            return None
        if self._tilt_over_since is None:
            self._tilt_over_since = now
        held = now - self._tilt_over_since
        if held < float(self.a.max_tilt_persist_s):
            return None
        return tilt, held

    def v_cap_exceeded(self, speed, now):
        """(speed, cap, held_s) once the speed has been over the cap for
        --v-cap-s, else None.

        Single-sample before 2026-09-20, which is why 0128 and 0134 both ended on
        this rule while NEITHER spent a measurable moment above 3 m/s across the
        whole flight -- one accepted PnP fix moves the estimate 0.4-1.4 m in a
        tick, and the velocity spike goes with it. A guard that cannot tell a
        transient from a fault is not measuring the fault.
        """
        cap = self.v_cap()
        if speed <= cap:
            self._v_over_since = None
            return None
        if self._v_over_since is None:
            self._v_over_since = now
        held = now - self._v_over_since
        if held < float(self.a.v_cap_s):
            return None
        return speed, cap, held

    def command(self, now, dt, roll_deg, pitch_deg, z_up, vz_up):
        """One control tick while airborne: sets self.thr, returns (roll, pitch, yaw) sticks."""
        if self.phase == "COURSE" and self.tracker is not None:
            if self._hold is None:
                try:
                    return self.command_course(now, dt)
                except Exception as exc:        # noqa: BLE001 -- the course law is the newest code on the path
                    # 2026-09-22: an exception here used to end the process -- throttle 0 at altitude
                    # and the MSP stream stopped. Land on the hover law instead (the flown LAND path);
                    # a second exception in that law is still the process's end.
                    import traceback
                    self.log.event("FAIL", f"course law raised {exc!r}: landing on the hover law")
                    for line in traceback.format_exc().rstrip().splitlines():
                        self.log.event("traceback", line)
                    self.request_land(f"course law raised {type(exc).__name__}")
                    self.tracker = None
                    # fall through to the hover law with the reference request_land just set
            else:
                # the hold: the hover law on the reference set at the loss, the yaw reference swept
                self.hover.yaw_ref = self._hold_yaw(now)
                self.ff = (np.zeros(2), np.zeros(2))
                self._pub_course(self._hold["out"], now, hold=1)
        if self.phase == "GATE_HOLD" and self.gate is not None:
            return self.command_gate(now, dt)
        if self.hover is None:
            cmd = self.law.step(dt, roll_deg, pitch_deg, self.z_ref_up, self.vz_ref(),
                                z_up, vz_up, integrate=self.phase != "LAND")
            sr, sp, _sy = cmd.sticks
            self.thr = cmd.throttle
            u_min, u_max = cmd.diag["u_min"], cmd.diag["u_max"]
            raw = self.poller.last.get("altitude")
            self.log.pub("alt", ("z_ref_up", "z_up", "vz_ref_up", "vz_up", "alt_i", "i_active", "lifted",
                                 "u_min", "u_max", "throttle", "baro_raw_m"),
                         (self.z_ref_up, z_up, self.vz_ref(), vz_up, self.law.alt_i, int(self.law.i_active),
                          int(self.law.lifted), u_min, u_max, self.thr,
                          raw[1]["alt_m"] - (self.alt0 or 0.0) if raw else float("nan")), now)
            return sr, sp, 0.0
        p, v, eul, _ = self.est.pose()
        with self.est.lock:
            w = self.est.e.w_body.copy()
        roll, pitch, yaw = self.attitude(eul)
        v_ref, a_ff = self.ff
        out = self.hover.step(dt, p, v, roll, pitch, yaw, w, z_up, vz_up, self.z_ref_up, self.vz_ref(),
                              v_ref_ne=v_ref, a_ff_ne=a_ff, hover_throttle=self.u_hover)
        self.thr = out["throttle"]
        self.log.pub("hover", ("wr_cmd", "wp_cmd", "wy_cmd", "wr_raw", "wp_raw", "wy_raw",
                               "wr_meas", "wp_meas", "wy_meas", "roll_ref", "pitch_ref", "yaw_ref",
                               "roll", "pitch", "yaw", "a_n", "a_e", "err_n", "err_e", "alt_int", "tilt_deg",
                               "p_ref_n", "p_ref_e", "v_ref_n", "v_ref_e", "circle_cross", "circle_progress"),
                     (*np.degrees(out["w_cmd"]), *np.degrees(out["w_raw"]), *np.degrees(w),
                      *np.degrees(out["att_ref"]), math.degrees(self.hover.yaw_ref),
                      math.degrees(roll), math.degrees(pitch), math.degrees(yaw), *out["a_ne"],
                      *out["pos_err"], out["alt_int"], math.degrees(out["tilt"]),
                      *self.hover.p_ref, *v_ref,
                      *((self.circle_state.get("cross_track", 0.0), self.circle_state.get("progress", 0.0))
                        if self.phase == "CIRCLE" and self.circle_state else (0.0, 0.0))), now)
        return self.cascade_sticks(out)

    def cascade_sticks(self, out):
        """The hover cascade's output as sticks for the FC's mode. ACRO: the rate sticks
        the cascade made (through the rate curve). ANGLE: its attitude REFERENCE as
        tilt-angle sticks -- Betaflight ANGLE flies `level_limit` degrees at full
        deflection (stick forward = nose down = -pitch aerospace) and yaw stays a rate
        -- so the FC's own attitude loop closes what the rate loop would have."""
        a = self.a
        if a.fc_mode != "angle":
            return out["sticks"]
        lim = math.radians(a.level_limit_deg)
        roll_ref, pitch_ref = out["att_ref"]
        sr = max(-1.0, min(1.0, roll_ref / lim)) * a.stick_signs[0]
        sp = max(-1.0, min(1.0, -pitch_ref / lim)) * a.stick_signs[1]
        sy = self.law.stick_for_rate(math.degrees(out["w_cmd"][2])) * a.stick_signs[2]
        return sr, sp, sy

    def command_course(self, now, dt):
        """The geometric tracker: body rates and specific thrust from the PQ1 spline,
        through the same plant layer as the hover law (sticks by the FC's rate curve,
        throttle by the one-number thrust map). State is the ESKF's, all three axes."""
        import hover_controller as hc
        a = self.a
        p, v, eul, _ = self.est.pose()
        with self.est.lock:
            w = self.est.e.w_body.copy()
        roll, pitch, yaw = self.attitude(eul)
        if a.fake_course_raise_s > 0 and now - self.t_phase > a.fake_course_raise_s:
            raise RuntimeError(f"--fake-course-raise-s {a.fake_course_raise_s:g}: the scripted failure")
        out = self.tracker.step(dt, p, v, roll, pitch, yaw, w)
        self.course_state = out
        if out.get("yaw_gate") is not None and out["yaw_gate"] != self._yaw_gate:
            pr = self.tracker.progress
            lab = str(pr.lap_gate_of[out["yaw_gate"]])
            self.log.event("yaw_gate", f"the nose on gate {lab} (crossing {out['yaw_gate']}) at s {out['s']:.1f} m"
                                       + ("" if self._yaw_gate is None else
                                          f"; gate {pr.lap_gate_of[self._yaw_gate]} lost or passed"))
            self._yaw_gate = out["yaw_gate"]
        if out.get("yaw_target") is not None and out["yaw_target"] != self._yaw_target:
            self.log.event("yaw_gate", f"the nose on gate {out['yaw_target']} at s {out['s']:.1f} m (the plan)")
            self._yaw_target = out["yaw_target"]
        if getattr(self, "_fc_thr", None) is not None:      # --course-law ohio's throttle_curve term
            thr = self._fc_thr.throttle_for(out["thrust"], self.u_hover, a.idle_throttle, a.max_throttle)
        else:
            thr = hc.thrust_to_throttle(out["thrust"], self.u_hover, a.idle_throttle, a.max_throttle,
                                        exp=float(getattr(a, "course_thrust_exp", 1.0)))
        if self.thr:
            thr = max(self.thr - a.thr_slew * dt, min(self.thr + a.thr_slew * dt, thr))
        self.thr = thr
        # ANGLE: the tracker's attitude demand to the FC's own attitude loop, yaw as a rate
        sticks = self.cascade_sticks({"sticks": self.hover.plant.sticks(out["rates"]),
                                      "att_ref": out["att_des"], "w_cmd": out["rates"]})
        self._pub_course(out, now, hold=0, rpy=(roll, pitch, yaw))
        return sticks

    def _pub_course(self, out, now, hold, rpy=None):
        """One `course` record: the tracker's tick, or (hold=1) the tick it was lost on, repeated
        while the hold lasts so the log says where the course stood and that it stood."""
        if rpy is None:
            _p, _v, eul, _ = self.est.pose()
            rpy = self.attitude(eul)
        roll, pitch, yaw = rpy
        self.log.pub("course", ("s", "closest", "v_cmd", "cross_track", "remaining", "x_d_n", "x_d_e", "x_d_d",
                                "a_cmd_n", "a_cmd_e", "a_cmd_d", "thrust", "wr_cmd", "wp_cmd", "wy_cmd",
                                "roll_des", "pitch_des", "yaw_ref", "roll", "pitch", "yaw", "done",
                                "crossing", "lap", "finished", "overshoot_m", "confidence",
                                "a_int_n", "a_int_e", "a_int_d", "hold"),
                     (out["s"], out["closest"], out["v_cmd"], out["cross_track"], out["remaining"],
                      *out["x_d"], *out["a_cmd"], out["thrust"], *np.degrees(out["rates"]),
                      *np.degrees(out["att_des"]), math.degrees(out["yaw_ref"]),
                      math.degrees(roll), math.degrees(pitch), math.degrees(yaw), int(out["done"]),
                      int(out["crossing"]), int(out["lap"]), int(out["finished"]), float(out["overshoot"]),
                      str(out["confidence"]), *out["a_int"], int(hold)), now)

    # ---- --course-lost hold: stop on the estimate, sweep the camera, resume (2026-09-22) ----
    def _enter_hold(self, now, p, z_up, eul, st, lost):
        """The track is lost in COURSE: the hover law takes over where the estimate is, at the
        height it is, with the trim the course had learned; the tracker is left where it was."""
        import hover_controller as hc
        a = self.a
        yaw = self.attitude(eul)[2]
        with self.est.lock:
            sig_h = math.hypot(*np.sqrt(np.diag(self.est.e.P)[:2]))
        self.hover.reset(self.thr)
        self.hover.set_reference(p[:2], yaw)
        self.z_ref_up = z_up
        self.ff = (np.zeros(2), np.zeros(2))
        # the course law's integral is the airframe's trim (enter_course seeded it the other way)
        a_int = np.asarray(self.tracker.a_int, float)
        self.hover.pos_int = a_int[:2].copy()
        self.hover.alt_int = -float(a_int[2]) * max(self.u_hover, 1e-3) / hc.G
        # sweep first toward where the course wanted the nose
        sign = 1.0 if hc.wrap_pi(float(st["yaw_ref"]) - yaw) >= 0.0 else -1.0
        self._hold = {"t0": now, "s": float(st["s"]), "yaw0": float(yaw), "dir": sign, "fix_t": [], "out": st}
        self.log.event("course_hold", f"map fixes lost for {lost:.1f} s (sigma_h {sig_h:.1f} m) at s {st['s']:.1f} m: "
                                      f"holding N {p[0]:.2f} E {p[1]:.2f} z_up {z_up:.2f} m, sweeping "
                                      f"+-{a.course_lost_yaw_span_deg:g} deg about yaw {math.degrees(yaw):.0f} deg at "
                                      f"{a.course_lost_yaw_dps:g} deg/s ({'right' if sign > 0 else 'left'} first); "
                                      f"resume on {a.course_lost_resume_k} ranged fixes within 1 s, land after "
                                      f"{a.course_lost_max_s:g} s")

    def _hold_yaw(self, now):
        """The yaw reference of the hold: a triangle wave of +-span about the heading at the
        loss, rate deg/s, starting toward `dir`; wrapped for the hover law."""
        import hover_controller as hc
        a = self.a
        h = self._hold
        span, rate = math.radians(a.course_lost_yaw_span_deg), math.radians(a.course_lost_yaw_dps)
        if span <= 0.0:
            return h["yaw0"]
        x = (rate * (now - h["t0"]) + span) % (4.0 * span)          # 0 .. 4 span, starts at `span`
        tri = x - span if x <= 2.0 * span else 3.0 * span - x         # -span .. +span, rising through 0 first
        return hc.wrap_pi(h["yaw0"] + h["dir"] * tri)

    def _leave_hold(self, now, p, eul, n_fixes):
        """Ranged fixes are back: re-engage the tracker, bumpless, at the arc length it left
        (CourseProgress keeps its own station and the crossings it counted)."""
        h = self._hold
        yaw = self.attitude(eul)[2]
        self.tracker.reset(p, yaw, s=h["s"])
        self.ff = (np.zeros(2), np.zeros(2))
        self._hold = None
        self.log.event("course_resume", f"{n_fixes} ranged fixes within 1 s after {now - h['t0']:.1f} s of hold: "
                                        f"the course resumes at s {h['s']:.1f} m from N {p[0]:.2f} E {p[1]:.2f}, "
                                        f"yaw {math.degrees(yaw):.0f} deg")

    def enter_course(self):
        """The course from the hover point: an approach segment onto the race spline."""
        import course_path
        import geo_tracker
        from aigp.registry import YAW_SOURCES   # populated by geo_tracker's import of aigp.traj.yaw
        a = self.a
        hover_ned = np.array([self.hover.p_ref[0], self.hover.p_ref[1], -a.hover_alt])
        # Built WITH its stop, not mutated into shape afterwards.
        self.course = course_path.CoursePath(
            hover_ned, self.course_race, stop_past_m=a.course_stop_past_m,
            stop_after_gate=a.course_stop_after_gate or None,
            course_map=(getattr(a, "course_files", None) or {}).get("map"))   # the run's course's map (progress, its crossings)
        gains = geo_tracker.GeoGains(cruise=a.course_cruise, tilt_max=math.radians(a.course_tilt_max_deg),
                                     att_slew=math.radians(a.course_att_slew_dps), e_v_max=a.course_ev_max,
                                     a_z_lim=a.course_az_max, yaw_mode=a.course_yaw,
                                     # the reference's own rate fed forward: without it the nose trails a
                                     # moving reference by rate/kyaw -- 60 deg at handoff's 60 deg/s, the
                                     # gate out of frame exactly while turning. plan since 2026-09-19,
                                     # handoff since 2026-09-20 pm (its rate went 20 -> 60 deg/s)
                                     k_yaw_ff=YAW_SOURCES.get(a.course_yaw).feed_forward,   # plan, plan_occl, handoff: 1
                                     yaw_handoff_s=a.course_yaw_handoff_s,
                                     yaw_handoff_rate=math.radians(a.course_yaw_dps),
                                     # --course-law (2026-10-14): pq1, the flown law (alias geometric); timed_line
                                     # the sim racing line's; ohio its terms (--course-ohio-terms)
                                     law=getattr(a, "course_law", "pq1"),
                                     ohio_terms=tuple(t for t in getattr(a, "course_ohio_terms", "").split(",") if t),
                                     yaw_accel_max=(math.radians(a.course_yaw_accel_dps2)
                                                    if getattr(a, "course_yaw_accel_dps2", 0.0) > 0 else float("nan")),
                                     # kx, kv, ki, the integral clamps, e_x_max, the governor and the attitude
                                     # gains: every one a --course-* option since 2026-09-21 (seqlib.args
                                     # COURSE_GAIN_DESTS). kx and kv were literals in GeoGains until then.
                                     **course_gain_kwargs(a))
        # the crossing counter with its --course-progress rule (course_progress.PROGRESS_RULES; an
        # unknown name raises here): the same object the tracker would build itself under `sequential`
        progress = self.course.progress(rule=a.course_progress, pass_time_s=a.course_progress_pass_time_s)
        if getattr(self, "_ctl_native", False):
            from seqlib.native_ctl import NativeGeometricTracker      # stage 3b of the C++ port
            self.tracker = NativeGeometricTracker(self.course, gains, progress=progress)
        else:
            self.tracker = geo_tracker.make_course_law(self.course, gains, progress=progress)   # --course-law, by the registry
        if self.yaw_plan is not None:
            # Loaded and checked at PREFLIGHT (above); set_yaw_plan checks the span again
            # against the joined path, which is what the tracker actually reads.
            self.tracker.set_yaw_plan(self.yaw_plan)
        if getattr(a, "course_speed_table", None):
            from seqlib.args import load_speed_table
            _tab = load_speed_table(a.course_speed_table)
            self.tracker.set_speed_table(_tab["s"], _tab["v"])
        p, v, eul, _ = self.est.pose()
        self.tracker.reset(p, self.attitude(eul)[2])
        if a.course_ki_xy > 0 or a.course_ki_z > 0:
            import hover_controller as hc
            # the hover law has just spent TAKEOFF and HOVER finding the airframe's trim: its
            # pos_int (m/s^2, world NE) and alt_int (throttle) are the biases the course would
            # otherwise re-learn from 0.3-0.4 m of standing error (0143-0145). alt_int through
            # the thrust map: throttle u_hover * a / g <-> a = alt_int * g / u_hover
            a_z = -float(self.hover.alt_int) * hc.G / max(self.u_hover, 1e-3)     # NED: a throttle surplus is an UP demand
            self.tracker.seed_integral(self.hover.pos_int, a_z)
            self.log.event("info", f"course integral: ki xy {a.course_ki_xy:g} z {a.course_ki_z:g} 1/s^3, clamps "
                                   f"{gains.a_int_max[0]:g}/{gains.a_int_max[2]:g} m/s2; seeded from the hover law: "
                                   f"N {self.tracker.a_int[0]:+.2f} E {self.tracker.a_int[1]:+.2f} D {self.tracker.a_int[2]:+.2f} m/s2 "
                                   f"(pos_int {np.round(self.hover.pos_int, 2).tolist()}, alt_int {self.hover.alt_int:+.4f} throttle)")
        self.course_state = None
        self.log.event("info", f"course: {self.course.describe()}; cruise {a.course_cruise:.2f} m/s, "
                               f"tilt max {a.course_tilt_max_deg:.0f} deg, stop at s {self.course.s_end:.1f} m; "
                               f"gains kx {gains.kx[0]:g}/{gains.kx[2]:g} kv {gains.kv[0]:g}/{gains.kv[2]:g} (xy/z); "
                               f"demand clamps: position error {gains.e_x_max:g} m, velocity error {a.course_ev_max:g} m/s, vertical "
                               f"{a.course_az_max:g} m/s2, attitude slew {a.course_att_slew_dps:g} deg/s; yaw {a.course_yaw}"
                               + (f" (the gate ahead until {a.course_yaw_handoff_s:g} s without a fix within "
                                  f"{gains.yaw_handoff_within_m:g} m of it, then the next at {a.course_yaw_dps:g} deg/s)"
                                  if a.course_yaw == "handoff" else "")
                               + f"; lost: {self._lost_describe()}")
        self._yaw_gate = None
        self._yaw_target = None
        self._hold = None
        if a.fake_vision_drop is not None and isinstance(self.gate_source, FakeMapGateSource):
            t_now = mono()
            self.gate_source.outage = (t_now + a.fake_vision_drop[0], t_now + a.fake_vision_drop[1])
            self.log.event("info", f"fake vision drop: no sightings from {a.fake_vision_drop[0]:g} to "
                                   f"{a.fake_vision_drop[1]:g} s after COURSE begins (t {t_now:.3f})")
        self.set_phase("COURSE")

    def _lost_describe(self):
        a = self.a
        land = (f"; land after {a.course_lost_land_s:g} s without a fix" if a.course_lost_land_s > 0
                else "; no landing on a lost track (a loud warning only)")
        if a.course_lost != "hold":
            return "fly_on (dead-reckon inside the corridor and the fence)" + land
        return (f"hold after {a.course_lost_after_s:g} s without a fix (sweep +-{a.course_lost_yaw_span_deg:g} deg at "
                f"{a.course_lost_yaw_dps:g} deg/s, resume on {a.course_lost_resume_k} ranged fixes within 1 s, land "
                f"after {a.course_lost_max_s:g} s)" + land)

    def command_gate(self, now, dt):
        """The gate hold: the hover cascade with its reference from the anchor
        (gate_hold.GateHold); sightings were fed in the phase logic this tick."""
        p, v, eul, _ = self.est.pose()
        with self.est.lock:
            w = self.est.e.w_body.copy()
        roll, pitch, yaw = self.attitude(eul)
        z_up, vz_up = self.z_up()
        out = self.gate.step(dt, now, p, v, roll, pitch, yaw, w, z_up, vz_up,
                             hover_throttle=self.u_hover)
        self.gate_state = out
        self.thr = out["throttle"]
        self.z_ref_up = out["z_ref_up"]
        self.ff = (np.asarray(out["v_ref"][:2], float), np.zeros(2))
        an = self.gate.anchor
        if out["phase"] != self._gate_sub:
            # the transit's sub-phases as events (HOLD and the re-hover arrival have their own)
            if out["phase"] == "TURN":
                self.log.event("gate_turn", f"at the exit point (N {p[0]:.2f} E {p[1]:.2f}); turning to yaw "
                                            f"{math.degrees(self.gate.plan['yaw_rehover']):.0f} deg; anchor age {out['age']:.1f} s, "
                                            f"blind budget {out['blind_left']:.1f} s left")
            elif out["phase"] == "REHOVER":
                self.log.event("gate_rehover", f"turned (yaw {math.degrees(yaw):.0f} deg, ref {math.degrees(out['yaw_ref']):.0f}); "
                                               f"to the re-hover point; anchor age {out['age']:.1f} s, "
                                               f"blind budget {out['blind_left']:.1f} s left")
            self._gate_sub = out["phase"]
        self.log.pub("gatehold", ("sub", "mode", "latched", "age_s", "p_ref_n", "p_ref_e", "p_ref_d", "yaw_ref",
                                  "err_n", "err_e", "wr_cmd", "wp_cmd", "wy_cmd", "roll", "pitch", "yaw",
                                  "tilt_deg", "n_fused", "n_rejected", "land", "settled", "hold_err", "blind_left_s"),
                     (out["phase"], out["mode"], int(out["latched"]), out["age"], *out["p_ref"],
                      math.degrees(out["yaw_ref"]), *out["pos_err"], *np.degrees(out["w_cmd"]),
                      math.degrees(roll), math.degrees(pitch), math.degrees(yaw), math.degrees(out["tilt"]),
                      an.n_accepted, an.n_rejected, int(out["land"]), int(out["settled"]), out["hold_err"],
                      out["blind_left"]), now)
        if out["land"]:
            self.gate_done = True
            self.request_land(f"gate hold: {'nothing latched' if not an.latched else 'sightings lost'} "
                              f"(mode {out['mode']}, {an.n_offered} offered, {an.n_accepted} fused)")
        return self.cascade_sticks(out)

    def enter_gate_hold(self, now):
        """From the hover point: the anchor has been fed since engage on the pad, so it is
        normally latched already -- approach, hold (METHOD 6.6)."""
        import gate_hold
        a = self.a
        hold_cls = gate_hold.GateHold
        if getattr(self, "_ctl_native", False):
            from seqlib.native_ctl import NativeGateHold as hold_cls       # stage 3d of the C++ port
        self.gate = hold_cls(None, None, anchor=self.anchor, hover=self.hover,
                             approach_mps=a.gate_approach_mps,
                             settle_m=a.gate_settle_m, settle_mps=a.gate_settle_mps,
                             settle_deg=a.gate_settle_deg, settle_s=a.gate_settle_s,
                             transit_m=a.gate_transit_m, transit_mps=a.gate_transit_mps,
                             turn_deg=a.gate_turn_deg, turn_dps=a.gate_turn_dps,
                             turn_start_m=None if a.gate_turn_start_m < 0 else a.gate_turn_start_m,
                             rehover_behind_m=None if a.gate_rehover_behind_m < 0 else a.gate_rehover_behind_m,
                             rehover_right_m=a.gate_rehover_right_m, blind_margin_s=a.gate_blind_margin_s)
        p, v, eul, _ = self.est.pose()
        yaw = self.attitude(eul)[2]
        z_up, _ = self.z_up()
        self.gate.engage(now, p, yaw, z_up, throttle_now=self.thr, keep_anchor=True)
        self.gate_state = None
        self.t_gate_hold = None
        self.t_gate_rehover = None
        self._gate_sub = None
        an = self.anchor
        if a.gate_transit_m > 0:
            plan = self.gate.plan_transit()
            self.log.event("info", f"gate transit after the hold: {a.gate_transit_m:.2f} m through the opening at "
                                   f"{a.gate_transit_mps:.2f} m/s, turn {a.gate_turn_deg:+.0f} deg at {a.gate_turn_dps:.0f} deg/s "
                                   f"from {self.gate.turn_start_m:.2f} m past the plane, "
                                   f"re-hover {self.gate.rehover_behind_m:.2f} m behind, {a.gate_rehover_right_m:+.2f} m right, "
                                   f"{a.gate_rehover_s:.0f} s; settled = within {a.gate_settle_m:.2f} m, {a.gate_settle_mps:.2f} m/s, "
                                   f"{a.gate_settle_deg:.0f} deg for {a.gate_settle_s:.1f} s"
                                   + (f"; blind budget {plan['blind_s']:.1f} s" if plan else ""))
        self.log.event("info", f"gate hold: {a.gate_hold_m:.2f} m in front of the gate, {an.above_m:.2f} m above the centre, "
                               f"hold {a.gate_hold_s:.0f} s; "
                               f"anchor {'latched' if an.latched else 'not latched yet'} ({an.n_accepted} fused, "
                               f"{an.n_rejected} rejected); stale after {a.gate_stale_s:.1f} s, lost after "
                               f"{a.gate_lost_s:.1f} s; approach {a.gate_approach_mps:.2f} m/s")
        if an.latched and self.gate.slew is not None:
            self.log.event("gate_approach", f"hold point N {self.gate.slew.p1[0]:.2f} E {self.gate.slew.p1[1]:.2f}, "
                                            f"yaw {math.degrees(self.gate.yaw_ref):.1f} deg, "
                                            f"{self.gate.slew.L:.2f} m away")
        self.set_phase("GATE_HOLD")

    def gate_hold_above(self):
        """The hold point's height above the opening centre: --gate-hold-above-m, or
        by default 0.25 m under a 2.5 m hold (the partial regime needs the top edge
        in frame for the height, METHOD 6.6 item 3) and 0 otherwise."""
        a = self.a
        if a.gate_hold_above_m >= 0.0:
            return float(a.gate_hold_above_m)
        return 0.25 if 0.0 < a.gate_hold_m < 2.5 else 0.0

    def start_gate(self, now):
        """At engage, on the pad: the anchor and the sighting source. From here every
        accepted sighting is fused into the ESKF (the landmark latched from the first
        --gate-latch-k consistent ones), whatever the law flies."""
        import gate_hold
        a = self.a
        d = a.gate_hold_m if a.gate_hold_m > 0 else a.gate_range_m
        self._gate_land_asked = False
        if a.walk > 0:
            self.start_walk(now)
            return
        if a.gate_map:
            self.start_map(now)
            return
        above = self.gate_hold_above()
        self.anchor = gate_hold.GateAnchor(d, k_latch=a.gate_latch_k, stale_s=a.gate_stale_s,
                                           lost_s=a.gate_lost_s, acquire_timeout_s=a.gate_acquire_s, above_m=above,
                                           latch_partial=a.gate_latch_partial)
        self.anchor.engage(now)
        # --camera-pitch pad on the single gate (the box, the pad's gate hold): its opening centre
        # --pad-gate-height up, as gate 1's is on the map; nothing is offered the anchor before it
        self._pitch = None if a.camera_pitch == "pad" else 0.0
        self._pitch_ds, self._pitch_t0, self._pitch_gate = [], now, "the gate"
        self._ramp_hold = 0.0
        self._start_refused = None
        self.pad_pitch = None
        p, v, eul, _ = self.est.pose()
        yaw = self.attitude(eul)[2]
        if a.gate_source == "fake":
            # a gate --gate-range-m ahead of the nose at engage, its centre --hover-alt above
            # the pad, facing the drone
            R = gate_hold.rot_ned(0.0, 0.0, yaw)
            p_gate = p + R @ np.array([d + 0.3, 0.2, 0.0])
            p_gate[2] = p[2] - a.hover_alt
            self.gate_source = FakeGateSource(p_gate, -R[:, 0], partial=a.gate_fake_partial)
            self.log.event("info", f"gate source: fake gate at N {p_gate[0]:.2f} E {p_gate[1]:.2f} D {p_gate[2]:.2f}"
                                   + (" seen as complete partial fits" if a.gate_fake_partial else ""))
        elif a.gate_source == "camera":
            if self.camera is None:
                self.log.event("FAIL", "gate source camera: no camera; sightings will not come")
                self.gate_source = None
            elif isinstance(self.gate_source, CameraGateSource):
                self.gate_source.poll(now, self.est)                # drop what queued between flights
                self.log.event("info", f"gate source: the camera tap again ({self.gate_source.n_frames} frames so far)")
            else:
                # the window has to admit the pad's fits (--gate-range-m out), the hold's, and
                # with a circle every range the lap sees (gate_range_window)
                r_min, r_max = gate_range_window(a)
                self.gate_source = CameraGateSource(self.camera, d, self.attitude_at,
                                                    self.log, min_area_px=a.gate_min_area_px, range_min_m=r_min,
                                                    range_max_m=r_max, cam_dt_s=a.cam_dt_ms * 1e-3,
                                                    param_rows=self._worker_params())
                self.log.event("info", f"gate source: the camera tap ({'full frame' if a.gate_tap_width <= 0 else str(a.gate_tap_width) + ' px wide'}), "
                                       f"range window {r_min:.1f}-{r_max:.1f} m"
                                       + (f", partial (line) fits under ~2.4 m, hold {above:.2f} m above the centre" if d < 2.5 else "")
                                       + (f" (widened for the circle's lap)" if a.circle_radius > 0 else ""))
        self.log.event("info", f"gate fusion: latch on {a.gate_latch_k} consistent sightings within {a.gate_acquire_s:.0f} s "
                               f"of engage{' (square fits, or partial fits with a horizontal edge: the pad under %.1f m sees no whole square)' % PAD_SQUARE_MIN_M if a.gate_latch_partial else ''}, "
                               f"then every sighting into the ESKF at its capture time; "
                               f"stale {a.gate_stale_s:.1f} s, lost {a.gate_lost_s:.1f} s -> land"
                               + (f"; camera pitch measured on the pad at idle before the ramp ({a.pad_pitch_frames} "
                                  f"frames of the gate, its centre {a.pad_gate_height:.3f} m up, the lens "
                                  f"{a.pad_camera_height} m; within +-{a.pad_pitch_max_deg:g} deg"
                                  + (f" of the mount's {a.pad_pitch_mount_deg:+g}" if a.pad_pitch_mount_deg else "") + ", IQR "
                                  f"{a.pad_pitch_iqr_deg:g} deg)" if self._pitch is None else "; camera pitch from the file"))

    def start_walk(self, now):
        """--walk: every frame through the detector's observe_all with no map and no fusion. What the map will be
        built from: the sightings, their corner pixels, and the calibration they were solved through."""
        import camera_model
        a = self.a
        self.anchor, self.mapfuse = None, None
        self._walk = dict(t0=now, t_said=now, frames=0, seen=0, sight=0, cornered=0, recent=[])
        src = camera_model.CALIB_SOURCE
        with open(src, encoding="utf-8") as f:
            text = f.read()
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        tap = int(a.gate_tap_width) if a.gate_source == "camera" else 0
        self.log.pub("walk_camera", ("drone", "calibration_path", "calibration_sha256", "image_width", "tap_width", "detector",
                                     "calibration_json"),
                     (str(a.drone), str(src), sha, int(camera_model.IMG_W), tap, str(a.gate_detector), text), now)
        self.log.event("walk", f"camera: {a.drone}'s {src} (sha256 {sha[:12]}): fx {camera_model.FX:.1f} fy {camera_model.FY:.1f} "
                               f"cx {camera_model.CX:.1f} cy {camera_model.CY:.1f} at {camera_model.IMG_W} px, tilt "
                               f"{camera_model.CAMERA_TILT_DEG:+.2f} deg, detector on the {tap or camera_model.IMG_W} px tap")
        if a.gate_source == "fake":
            import map_fusion
            self.gate_source = FakeMapGateSource(map_fusion.load_map("survey"))
            self.log.event("info", "gate source: the map's openings seen from the estimate (fake)")
        elif self.camera is None:
            self.log.event("FAIL", "gate source camera: no camera; the walk will record no sightings")
            self.gate_source = None
        else:
            if isinstance(self.gate_source, CameraGateSource):
                self.gate_source.stop()
            self.gate_source = CameraGateSource(self.camera, a.gate_range_m, self.attitude_at, self.log,
                                                min_area_px=a.gate_min_area_px, map_mode=True, cam_dt_s=a.cam_dt_ms * 1e-3,
                                                param_rows=self._worker_params(), walk=True)
            self.log.event("info", f"gate source: the camera tap, every blob through observe_all, detector {a.gate_detector}")

    def _poll_walk(self, now):
        """Every control tick of a --walk: log what the detector saw; nothing else reads it."""
        if self.gate_source is None:
            return
        w = self._walk
        for t_cap, ss, det_ms, level_rp in self.gate_source.poll(now, self.est):
            roll, pitch = level_rp if level_rp is not None else (float("nan"), float("nan"))
            self.log.pub("walk_frame", ("t_cap", "n_sight", "det_ms", "roll_rad", "pitch_rad"),
                         (float(t_cap), len(ss), float(det_ms), float(roll), float(pitch)), now)
            w["frames"] += 1
            w["seen"] += int(len(ss) > 0)
            corners = getattr(ss, "corners", None) or [(None, None, None)] * len(ss)
            for s_, (uv8, vis8, c4) in zip(ss, corners):
                n = s_.normal_body if s_.normal_body is not None else (0.0, 0.0, 0.0)
                uv = np.full((8, 2), np.nan) if uv8 is None else uv8.reshape(8, 2)
                vis = np.zeros(8) if vis8 is None else vis8.reshape(8)
                c = np.full((4, 2), np.nan) if c4 is None else c4.reshape(4, 2)
                w["sight"] += 1
                w["cornered"] += int(uv8 is not None or c4 is not None)
                self.log.pub("walk_sight", WALK_SIGHT_FIELDS,
                             (float(t_cap), int(s_.frame), int(s_.det), str(s_.method), int(s_.range_trusted), *map(float, s_.pos_body),
                              *map(float, n), float(s_.reproj_px), float(s_.area_px), int(s_.opening_center),
                              *map(float, uv.ravel()), *map(float, vis), *map(float, c.ravel())), now)
        if now - w["t_said"] >= 5.0:
            w["recent"].append((w["frames"], w["seen"]))
            f0, s0 = w["recent"][-2] if len(w["recent"]) > 1 else (0, 0)
            self.log.event("walk", f"{now - w['t0']:.0f} s: {w['seen'] - s0} of the last {w['frames'] - f0} frames saw a gate; "
                                   f"{w['sight']} sightings so far, {w['cornered']} with corners")
            w["t_said"] = now

    def start_map(self, now):
        """--gate-map: at engage, on the pad, every sighting of every frame is matched to
        the 11 openings and fused (flight_client/map_fusion.py). The start box is the
        origin, so no landmark is latched: the first fixes on gate 1 are the check."""
        import map_fusion
        a = self.a
        self.anchor = None
        if a.native_est == "on":
            import map_fusion_native as fusion_cls_mod       # stage 2b of the C++ port: the fusion in C++
            fusion_cls = fusion_cls_mod.NativeMapFusion
        else:
            fusion_cls = map_fusion.MapFusion
            if a.gate_map_view_corr:
                raise RuntimeError("--gate-map-view-corr is the C++ fusion's only (--native-est on, or the ROS 2 graph)")
        # GPN's switches (seqlib.map_noise.map_kwargs: the partial rows, the point, near-field, capture epochs, map states),
        # each passed only when on; both fusions take them all
        self.mapfuse = fusion_cls(map_gates(a), noise=map_noise(a), lost_sigma_m=a.gate_map_lost_sigma,
                                  tau_c=a.gate_map_tau_c, snap=(a.gate_map_reloc == "snap"), sigma_p0=0.5,
                                  normal_max_range_m=6.0,    # the FC's roll/pitch are fused; past this a v2 normal gives yaw only (map_fusion)
                                  bearing_range_ratio=a.gate_map_bearing_range_ratio, **map_kwargs(a))
        self._map_t0 = now
        self._map_init = None
        self._start_refused = None              # start_pose_check: the violations when it refuses the takeoff
        # --camera-pitch pad (METHOD 5.4): the tilt correction (rad) once measured on the pad,
        # None while RAMP holds the idle for it; 0.0 = the file's tilt
        self._pitch = None if a.camera_pitch == "pad" and a.gate_map_init_gate else 0.0
        self._pitch_ds, self._pitch_t0, self._pitch_gate = [], now, f"gate {a.gate_map_init_gate}"
        self._ramp_hold = 0.0
        self.pad_pitch = None
        if a.gate_source == "fake":
            self.gate_source = FakeMapGateSource(self.mapfuse.gates)
            self.log.event("info", "gate source: the map's openings seen from the estimate (fake)")
        elif self.camera is None:
            self.log.event("FAIL", "gate source camera: no camera; sightings will not come")
            self.gate_source = None
        elif isinstance(self.gate_source, CameraGateSource) and self.gate_source.map_mode:
            self.gate_source.poll(now, self.est)
            self.log.event("info", f"gate source: the camera tap again ({self.gate_source.n_frames} frames so far)")
        else:
            if isinstance(self.gate_source, CameraGateSource):
                self.gate_source.stop()
            self.gate_source = CameraGateSource(self.camera, a.gate_range_m, self.attitude_at,
                                                self.log, min_area_px=a.gate_min_area_px, map_mode=True,
                                                cam_dt_s=a.cam_dt_ms * 1e-3,
                                                param_rows=self._worker_params())
            if a.gate_upright != "body":          # the flown body-frame test has no vertical to turn: nothing is sent
                self.gate_source.tilt_fn = self._pad_tilt
            if getattr(self, "motion_src", None) is not None:
                self.gate_source.motion_fn = self.motion_at
                self.log.event("info", "rolling-shutter correction ON (DET_RS_CORRECT): each frame's sightings moved "
                                       f"to its capture time over a {params.get('DET_RS_READOUT_MS', live=True):g} ms "
                                       "readout with the FC gyro and the ESKF's velocity")
            self.log.event("info", f"gate source: the camera tap, every blob through observe_all "
                                   f"({'full frame' if a.gate_tap_width <= 0 else str(a.gate_tap_width) + ' px wide'}), "
                                   f"detector {a.gate_detector}"
                                   + (" (v2 in C++)" if a.gate_detector != "classical"
                                      and a.native in ("detector", "both") else ""))
        # What SCREENS that detector's output, stated rather than implied. The three
        # things that were silently absent on 2026-09-19 (board_vs_checkout.md 5, items
        # 2 and 4): the publish gate, the mode, the acceptance filter. The detector's
        # worker prints the same three from the MODULES a line later
        # (vision_proc._announce); the two lines agreeing is the check.
        self.log.event("info", "gate screens: DET_VERIFIED_ONLY "
                               + ("ON (the publish gate)" if params.get("DET_VERIFIED_ONLY", live=True)
                                  else "OFF -- --allow-unverified: EVERY v2 candidate reaches map_fusion")
                               + f", detector_mode {params.get('GATE_DETECTOR_MODE', live=True) or 'classical'}"
                               + ", localize filter "
                               + ("off (DET_V2_LOCALIZE_FILTER=0)"
                                  if not params.get("DET_V2_LOCALIZE_FILTER", live=True) else "on")
                               + (" -- CLASSICAL run, none of this is in the loop"
                                  if a.gate_detector == "classical" else ""))
        # Which V3 arms this run flies, from the parameters the worker is handed (2026-10-13), so
        # `--gate-detector V3` is visible on the pad and a value an explicit layer moved against the
        # preset is named. The worker prints the same arms from its loaded modules a line later
        # (vision_proc._screens). Nothing under V1pV2 with every arm at its default: that run's
        # record is the one 0185 made.
        if a.gate_detector != "classical":
            import detector_presets
            _snap = params.snapshot()
            _line = detector_presets.arms_line(a.gate_detector, lambda k: params.get(k, live=True),
                                               lambda k: _snap[k]["source"], default=params.default)
            if _line:
                self.log.event("info", _line)
        self.log.event("info", f"map fusion: 11 openings, lost past sigma_h {a.gate_map_lost_sigma:.1f} m, "
                               f"tau_c {a.gate_map_tau_c:.1f} s, relocalisation -> {a.gate_map_reloc}; "
                               f"no takeoff before {a.gate_latch_k} fixes; no fix for {a.gate_lost_s:.1f} s -> land "
                               f"(takeoff and hover; COURSE flies on); start pose check "
                               + ("OFF (--no-start-pose-check)" if a.no_start_pose_check else
                                  f"on: no takeoff unless gate {a.gate_map_init_gate or '-'} puts the drone within "
                                  f"N -{a.start_max_back_m:g}..+{a.start_max_ne_m:g} m, E +-{a.start_max_ne_m:g} m, "
                                  f"D {a.start_max_d_m:g} m, heading {a.start_max_heading_deg:g} deg")
                               + ("; camera pitch measured on the pad at idle before the ramp "
                                  f"({a.pad_pitch_frames} frames of gate {a.gate_map_init_gate}, within +-{a.pad_pitch_max_deg:g} deg"
                                  + (f" of the mount's {a.pad_pitch_mount_deg:+g}" if a.pad_pitch_mount_deg else "") + ", "
                                  f"IQR {a.pad_pitch_iqr_deg:g} deg)" if self._pitch is None else "; camera pitch from the file"))

    def _pad_tilt(self):
        """The camera-pitch correction (rad, up-positive) in force: the pad's median once it is installed, 0
        while it is being measured and under `--camera-pitch file`. What the detector's worker adds to the
        file's tilt for its attitude vertical (CameraGateSource.tilt_fn, gate_detector.upright_for)."""
        return float(self._pitch or 0.0)

    def pad_pitch_frame(self, s, h_gate, cam_offset, level_rp):
        """--camera-pitch pad (METHOD 5.4): one frame of the drone sitting at idle on the pad.
        `s` is the frame's pad candidate (None: none), a sighting of the start gate -- gate 1
        on the map, the single gate in the box -- whose opening centre is `h_gate` m up. Its
        elevation against where it must be from the taped lens height gives
        the tilt correction; after --pad-pitch-frames of them the median is installed (every
        later sighting re-tilted by it), or the takeoff is refused on a flopped mount or a
        spread that says the drone moved. Call under the estimator's lock."""
        import camera_model
        import map_fusion
        a = self.a
        if s is None:
            return
        rp = level_rp if level_rp is not None else self.est.e.euler()[:2]
        d = map_fusion.pad_pitch(s, h_gate, a.pad_camera_height, cam_offset, *rp)
        if d is None:
            return
        self._pitch_ds.append((math.degrees(d), s.range_m))
        if len(self._pitch_ds) < a.pad_pitch_frames:
            return
        ds = np.array([x for x, _ in self._pitch_ds])
        med, iqr = float(np.median(ds)), float(np.subtract(*np.percentile(ds, [75, 25])))
        file_deg = math.degrees(camera_model.CAMERA_TILT_RAD)
        tilt = file_deg + med
        rng = float(np.median([r for _, r in self._pitch_ds]))
        mount = float(a.pad_pitch_mount_deg)     # --pad-pitch-mount-deg: 0 = the flown absolute check
        why = [w for w, bad in ((f"TILT {tilt:+.1f} DEG (LIMIT +-{a.pad_pitch_max_deg:g}"
                                 + (f" ABOUT THE MOUNT'S {mount:+g}" if mount != 0.0 else "") + "): THE MOUNT HAS FLOPPED",
                                 abs(tilt - mount) > a.pad_pitch_max_deg),
                                (f"SPREAD {iqr:.2f} DEG (LIMIT {a.pad_pitch_iqr_deg:g}): THE DRONE MOVED ON THE PAD",
                                 iqr > a.pad_pitch_iqr_deg)) if bad]
        planned = getattr(a, "camera_tilt_planned_deg", None)
        if planned is not None:      # the heading table's planned tilt against the measured one (seqlib/tilt_tables.py)
            from seqlib import tilt_tables
            from seqlib import course as course_mod      # the tables of the run's course (PQ1's: the global manifest)
            w = tilt_tables.refusal(tilt, float(planned), float(a.pad_tilt_tol_deg), delta_deg=med,
                                    man=course_mod.manifest(a.course_def) if getattr(a, "course_def", None) else None)
            if w:
                why.insert(1 if why and why[0].startswith("TILT") else 0, w)
        from seqlib import tilt_tables
        if why and tilt_tables.at_edge(med):      # the reading is the edge of the pad's span, not the camera's tilt (fusion_host.cpp the same)
            why.insert(len([w for w in why if w.startswith("TILT")]), tilt_tables.edge_note(tilt, med, file_deg))
        self.pad_pitch = dict(delta_deg=med, tilt_deg=tilt, file_deg=file_deg, iqr_deg=iqr, n=len(ds),
                              range_m=rng, gate=str(a.gate_map_init_gate) if self.mapfuse is not None else "single",
                              ok=not why)
        what = (f"{med:+.2f} deg on the file's {file_deg:+.2f} -> {tilt:+.2f} deg, IQR {iqr:.2f} deg over "
                f"{len(ds)} frames of {self._pitch_gate} at {rng:.1f} m")
        if not why:
            self._pitch = math.radians(med)
            self.log.event("camera_pitch", f"OK: {what}")
        elif a.no_start_pose_check:
            self._pitch = 0.0
            self.banner("WARN", ["camera pitch out of limits -- check OVERRIDDEN (`--no-start-pose-check`): "
                                 "flying at the file's tilt", what, "; ".join(why)])
        else:
            self._pitch = 0.0
            self._start_refused = "; ".join(why)
            self.banner("FAIL", ["camera pitch check FAILED -- NOT TAKING OFF", what, "; ".join(why),
                                 "pilot: DISARM.  look at the camera mount and keep the drone still on the pad",
                                 "a mount changed on purpose: set `camera_tilt_planned_deg` and `DET_CAMERA_TILT_DEG` in the run file"])

    def banner(self, kind, lines):
        """A block nobody can miss in the console: every line upper-case between rows of #,
        except what is in `backticks` -- a command to type, kept as it must be typed."""
        bar = "#" * 96
        self.log.event(kind, bar)
        for ln in lines:
            parts = ln.split("`")
            self.log.event(kind, "#####  " + "".join(p if i % 2 else p.upper() for i, p in enumerate(parts)))
        self.log.event(kind, bar)

    def start_pose_check(self, ii):
        """The start pose from gate 1 (map_fusion.init_from_gate) against --start-max-*: the one
        thing that catches a drooped camera before it flies (14 deg reads the height ~1.8 m wrong
        from the start box; every rule in the air uses the same wrong estimate). Out of limits:
        RAMP refuses the takeoff, unless --no-start-pose-check. Returns the violations."""
        a = self.a
        n, e, d = (float(x) for x in ii["p0"])
        hdg = (float(ii["yaw0_deg"]) + 180.0) % 360.0 - 180.0
        why = [f"{k} {v:+.2f} M (LIMIT {('-' if v < 0 else '+') if k == 'N' else '+-'}{lim:.2f})" for k, v, lim in
               (("N", n, a.start_max_back_m if n < 0 else a.start_max_ne_m), ("E", e, a.start_max_ne_m),
                ("D", d, a.start_max_d_m)) if abs(v) > lim]
        if abs(hdg) > a.start_max_heading_deg:
            why.append(f"HEADING {hdg:+.0f} DEG (LIMIT +-{a.start_max_heading_deg:.0f})")
        pose = f"gate {ii['gate']} at {ii['range_m']:.1f} m puts the drone at N {n:+.2f} E {e:+.2f} D {d:+.2f} m, heading {hdg:+.0f} deg"
        if not why:
            self.log.event("start_pose", f"OK: {pose} (limits N -{a.start_max_back_m:g}..+{a.start_max_ne_m:g} m, "
                                         f"E +-{a.start_max_ne_m:g} m, D {a.start_max_d_m:g} m, "
                                         f"heading {a.start_max_heading_deg:g} deg)")
        elif a.no_start_pose_check:
            self.banner("WARN", ["start pose out of limits -- check OVERRIDDEN (`--no-start-pose-check`): flying anyway",
                                 pose, "out of limits: " + "; ".join(why)])
        else:
            self._start_refused = "; ".join(why)
            self.banner("FAIL", ["start pose check FAILED -- NOT TAKING OFF",
                                 pose, "out of limits: " + "; ".join(why),
                                 "D wrong: the camera mount has moved.  N/E/heading wrong: not on the start box, not nose north",
                                 "pilot: DISARM.  put the drone on the start box; a box that moved is the course map's to say"])
        return why

    def _poll_map(self, now):
        import map_fusion
        a = self.a
        for t_cap, ss, det_ms, level_rp in self.gate_source.poll(now, self.est):
            t0 = mono()
            nd = getattr(ss, "netdet", None)      # --gate-detector learned: the frame's netdet (vision_proc)
            if nd is not None:
                self._netdet_recent.append(nd)
                del self._netdet_recent[:-NETDET_RECENT]
                self.log.pub("netdet", ("t_cap",) + NETDET_FIELDS,
                             (float(t_cap),) + tuple(nd[k] for k in NETDET_FIELDS), now)
                if not self._learned_pad_said and len(self._netdet_recent) >= NETDET_RECENT:
                    # the pad smoke inference: the worker's first NETDET_RECENT frames are the pad's
                    # (the gate source starts after the arm, so a PREFLIGHT check could not see one)
                    self._learned_pad_said = True
                    ok_, why_ = self.learned_pad_smoke()
                    self.log.event("learned_pad" if ok_ else "warn",
                                   ("OK: " if ok_ else "learned pad smoke: ") + why_)
            with self.est.lock:
                # --gate-map-point mid: every face fix at the gate's mid-plane before the pad pitch, the start pose and the fusion
                # (map_fusion.to_mid_plane; idempotent, so the fusion's own conversion in offer / init_from_gate is then a no-op)
                if getattr(self.mapfuse, "point", "as_is") != "as_is":
                    ss = [self.mapfuse.map_point(s_) for s_ in ss]
                if self._pitch is None:
                    if not self.est.e.armed:
                        g = self.mapfuse.gates[self.mapfuse.labels.index(str(a.gate_map_init_gate))]
                        self.pad_pitch_frame(map_fusion.pad_candidate(ss, a.pad_max_range_m), -float(g["p"][2]),
                                             self.mapfuse.cam_offset, level_rp)
                    continue                       # nothing fused before the pitch is known
                if self._pitch:
                    ss = [map_fusion.retilt_sighting(s_, self._pitch, self.mapfuse.cam_offset) for s_ in ss]
                if self._map_init is None and not self.est.e.armed and a.gate_map_init_gate:
                    # the start pose from the gate the drone is placed facing (MonoRace:
                    # stationary, once, pre-flight); the box prior only until a clean
                    # sighting arrives, 1 m / 10 deg being the pilot's placement
                    rp = level_rp if level_rp is not None else self.est.e.euler()[:2]
                    self._map_init = self.mapfuse.init_from_gate(ss, self.est.e, a.gate_map_init_gate, *rp, max_range_m=a.pad_max_range_m)
                    if self._map_init is not None:
                        ii = self._map_init
                        self.log.event("map_init", f"start pose from gate {ii['gate']} at {ii['range_m']:.1f} m: "
                                                   f"N {ii['p0'][0]:.2f} E {ii['p0'][1]:.2f} D {ii['p0'][2]:.2f}, heading {ii['yaw0_deg']:.0f} deg")
                        self.start_pose_check(ii)
                        continue
                # the FC's roll/pitch level the normal, not the ESKF's (METHOD 5.2; the replay does the same)
                n_exit0 = self.mapfuse.n_lost_exit
                res = self.mapfuse.offer(ss, self.est.e, now, level_rp=level_rp)
                sig_h = math.hypot(*np.sqrt(np.diag(self.est.e.P)[:2]))
                if self.mapfuse.n_lost_exit != n_exit0:  # --gate-map-lost-exit-frames: left LOST on a unique fix
                    x = self.mapfuse.lost_exits[-1]
                    self.log.event("lost_exit", f"left LOST on a unique fix of gate {x['gate']}: sigma_h "
                                                f"{x['sig_h_before']:.2f} -> {sig_h:.2f} m")
            offer_ms = (mono() - t0) * 1e3
            for s_, r_ in zip(ss, res.records):
                if self.tracker is not None and r_["accepted"] and not r_["bearing"]:
                    self.tracker.note_fix(r_["gate"])      # the course's yaw handoff watches the ranged fixes
                    if self._hold is not None:
                        self._hold["fix_t"].append(now)    # --course-lost hold: what ends it
                    # ...and the crossing counter, which nothing on the board fed until
                    # 2026-09-20: `crossing` was 0 and `confidence` dead_reckoned in every
                    # recorded run, so "course complete" meant arc length, not gates flown.
                    self.tracker.note_sighting(r_["gate"], s_.range_m)
                self.log.pub("mapgate", ("t_cap", "status", "gate", "accepted", "bearing", "method", "range_m",
                                         "az_deg", "el_deg", "reproj_px", "nis", "nis_f", "deweight", "sig_h",
                                         "n_hyp", "reloc", "det_ms", "offer_ms", "nx", "ny", "nz"),
                             (s_.t_cap, r_["status"], r_["gate"], int(r_["accepted"]), int(r_["bearing"]), s_.method,
                              s_.range_m, math.degrees(math.atan2(s_.pos_body[1], s_.pos_body[0])),
                              math.degrees(math.atan2(s_.pos_body[2], s_.pos_body[0])), s_.reproj_px,
                              float(r_["nis"]), float(r_["nis_f"]), float(r_["deweight"]), r_["sig_h"],
                              int(r_["n_hyp"]), int(r_["reloc"]), det_ms, offer_ms,
                              *(s_.normal_body if s_.normal_body is not None else (0.0, 0.0, 0.0))), now)
                if "mo_n" in r_:                                # --gate-map-states: the opening's map-error offset after this fix
                    self.log.pub("mapstate", ("t_cap", "gate", "accepted", "mo_n", "mo_e", "mo_d"),
                                 (s_.t_cap, r_["gate"], int(r_["accepted"]), float(r_["mo_n"]), float(r_["mo_e"]),
                                  float(r_["mo_d"])), now)
            # --gate-map-oosm-s: the rows an out-of-sequence fusion offered again, logged again, status "redo:<status>"; each
            # supersedes the earlier record of the same row (the course tracker heard the first one)
            for rss, rrecs in getattr(res, "redo", None) or ():
                for s_, r_ in zip(rss, rrecs):
                    self.log.pub("mapgate", ("t_cap", "status", "gate", "accepted", "bearing", "method", "range_m",
                                             "az_deg", "el_deg", "reproj_px", "nis", "nis_f", "deweight", "sig_h",
                                             "n_hyp", "reloc", "det_ms", "offer_ms", "nx", "ny", "nz"),
                                 (s_.t_cap, "redo:" + r_["status"], r_["gate"], int(r_["accepted"]), int(r_["bearing"]),
                                  s_.method, s_.range_m, math.degrees(math.atan2(s_.pos_body[1], s_.pos_body[0])),
                                  math.degrees(math.atan2(s_.pos_body[2], s_.pos_body[0])), s_.reproj_px,
                                  float(r_["nis"]), float(r_["nis_f"]), float(r_["deweight"]), r_["sig_h"],
                                  int(r_["n_hyp"]), int(r_["reloc"]), det_ms, offer_ms,
                                  *(s_.normal_body if s_.normal_body is not None else (0.0, 0.0, 0.0))), now)
            if res.reloc is not None:
                self.log.event("reloc", f"{'snapped to' if a.gate_map_reloc == 'snap' else 'hypothesis ready at'} "
                                        f"N {res.reloc['p'][0]:.2f} E {res.reloc['p'][1]:.2f} from gates {'+'.join(res.reloc['gates'])}")
            if self.mapfuse.n_accepted == a.gate_latch_k:
                self.log.event("map_fixes", f"{a.gate_latch_k} fixes on the pad, sigma_h {sig_h:.2f} m")
        lost = self.mapfuse.lost_s(now)
        # not from COURSE (2026-09-18): the course flies on through a gap on the IMU inside the
        # corridor and the fence box; the replays of 0081-0085 had a fix every frame at the gates
        if (lost > a.gate_lost_s and not self._gate_land_asked and self.phase in ("TAKEOFF", "HOVER", "CIRCLE", "SYSID")):
            self._gate_land_asked = True
            self.request_land("map fixes lost: no accepted sighting for %.1f s" % lost)
        if self._loop_n % 10 == 0:
            with self.est.lock:
                sig_h = math.hypot(*np.sqrt(np.diag(self.est.e.P)[:2]))
            m = self.mapfuse
            self.log.pub("assoc", ("n_offered", "n_accepted", "n_bearing", "n_reloc", "lost_s", "sig_h", "n_hyp",
                                   "det_frames", "det_ms"),
                         (m.n_offered, m.n_accepted, m.n_bearing, m.n_reloc, min(lost, 1e6), sig_h, len(m.reloc.hyps),
                          getattr(self.gate_source, "n_frames", -1), getattr(self.gate_source, "ms_last", float("nan"))), now)

    def _poll_gate(self, now):
        """Every control tick while a --gate-source runs: drain its sightings into the
        anchor (through the gate hold while that phase runs, so it can plan the approach
        on the latch), log each one, and land when the landmark is lost -- without the
        gate the ESKF has no position, and the barometer is never used (mode 1 lands on
        its own here; the gate hold's own mode does it in GATE_HOLD)."""
        if self.a.walk > 0:
            if self.phase == "WATCH":
                self._poll_walk(now)
            return
        if self.gate_source is not None and self.mapfuse is not None:
            self._poll_map(now)
            return
        if self.gate_source is None or self.anchor is None:
            return
        import camera_model
        import gate_hold
        an = self.anchor
        rp = None
        for s_ in self.gate_source.poll(now, self.est):
            if self._pitch is None:
                # --camera-pitch pad (METHOD 5.4) on the single gate: measured on the pad at idle,
                # nothing offered the anchor before it (it would latch on the file's tilt)
                if rp is None:
                    rp = self.attitude(self.est.pose()[2])[:2]      # the FC's roll/pitch level it, as on the map
                with self.est.lock:
                    if not self.est.e.armed:
                        self.pad_pitch_frame(gate_hold.pad_candidate(s_, self.a.pad_max_range_m), self.a.pad_gate_height,
                                             camera_model.CAM_OFFSET_BODY, rp)
                continue
            if self._pitch:
                gate_hold.retilt(s_, self._pitch, camera_model.CAM_OFFSET_BODY)
            with self.est.lock:
                r_ = (self.gate.sighting(s_, self.est.e, now) if self.gate is not None
                      else an.sighting(s_, self.est.e, now))
            lm, nm = an.last or (None, None)
            self.log.pub("gate", ("t_cap", "result", "accepted", "reason", "method", "stage", "height", "range_m",
                                  "az_deg", "el_deg", "nx", "ny", "nz", "reproj_px",
                                  "nis_lm", "acc_lm", "nis_n", "acc_n", "rewound_ms", "det_ms"),
                         (s_.t_cap, r_, int(s_.accepted), s_.reason, s_.method, s_.stage, int(s_.has_height), s_.range_m,
                          math.degrees(s_.az_rad), math.degrees(s_.el_rad),
                          *(s_.normal_body if s_.normal_body is not None else (0.0, 0.0, 0.0)),
                          s_.reproj_px,
                          -1.0 if (lm is None or lm.nis is None) else lm.nis,
                          -1 if lm is None else int(lm.accepted),
                          -1.0 if (nm is None or nm.nis is None) else nm.nis,
                          -1 if nm is None else int(nm.accepted),
                          -1.0 if lm is None else lm.rewound_ms,
                          getattr(self.gate_source, "ms_last", float("nan"))), now)
            if r_ == "latched":
                self.log.event("gate_latched", f"gate at N {an.p_L[0]:.2f} E {an.p_L[1]:.2f} D {an.p_L[2]:.2f} "
                               f"({-an.p_L[2]:.2f} m above the pad), normal N {an.n_L[0]:.2f} E {an.n_L[1]:.2f}, "
                               f"on {an.latch_method} fits"
                               + (f"; hold point N {self.gate.slew.p1[0]:.2f} E {self.gate.slew.p1[1]:.2f}, yaw "
                                  f"{math.degrees(self.gate.yaw_ref):.1f} deg"
                                  if self.gate is not None and self.gate.slew is not None else ""))
        mode = an.hold_mode(now)
        if (self.gate is None and mode == "land" and not self._gate_land_asked
                and self.phase in ("TAKEOFF", "HOVER", "CIRCLE", "SYSID")):
            self._gate_land_asked = True
            self.request_land("gate lost: " + ("nothing latched within %.0f s of engage" % self.a.gate_acquire_s
                                               if not an.latched else
                                               "no accepted sighting for %.1f s" % an.age(now) if an.age(now) > an.lost_s else
                                               "no sighting with the height for %.1f s" % an.height_age(now)))
        if self._loop_n % 10 == 0:
            self.log.pub("anchor", ("mode", "latched", "age_s", "height_age_s", "n_offered", "n_fused", "n_rejected",
                                    "n_partial", "n_partial_lr",
                                    "p_L_n", "p_L_e", "p_L_d", "n_L_n", "n_L_e", "det_frames", "det_ms"),
                         (mode, int(an.latched), an.age(now), an.height_age(now), an.n_offered, an.n_accepted, an.n_rejected,
                          an.n_partial, an.n_partial_lr,
                          *(an.p_L if an.latched else (float("nan"),) * 3), *(an.n_L[:2] if an.latched else (float("nan"),) * 2),
                          getattr(self.gate_source, "n_frames", -1), getattr(self.gate_source, "ms_last", float("nan"))), now)

    def enter_circle(self):
        """One circle from the hover point, the centre --circle-radius away along
        --circle-centre (the side of the turn by default). On the gate anchor the lap is
        first checked against the camera's field from the LATCHED gate (circle_gate_view):
        a lap that would lose the gate is not flown -- the drone lands from the hover
        instead of losing its position mid-circle."""
        a = self.a
        if getattr(self, "_ctl_native", False):
            from seqlib import native_ctl                                    # stage 3c of the C++ port
            self.circle = native_ctl.make_circle(a, self.hover.p_ref, self.hover.yaw_ref)
        else:
            self.circle = make_circle(a, self.hover.p_ref, self.hover.yaw_ref)
        c = self.circle
        centre = a.circle_centre or a.circle_dir
        self.log.event("info", f"circle ({a.circle_mode}): radius {c.R:.2f} m, {a.circle_speed:.2f} m/s, "
                               f"{a.circle_laps:g} lap(s) {a.circle_dir}, centre {centre} of the nose at "
                               f"N {c.centre[0]:.2f} E {c.centre[1]:.2f}, {c.duration:.1f} s nominal, yaw {a.circle_yaw}, "
                               f"bank {math.degrees(math.atan(a.circle_speed ** 2 / (c.R * G))):.1f} deg")
        if self.anchor is not None and self.anchor.latched:
            ok, why, _ = self.circle_view_check(c, self.anchor.p_L)
            if not ok:
                self.circle_done = True
                self.ff = (np.zeros(2), np.zeros(2))
                self.set_phase("LAND", f"circle refused, landing from the hover: {why}")
                return
        elif a.gate_source == "none":
            self.log.event("info", "circle on the IMU-only estimate: the follower walks with the drift; "
                                   "--fence-xy and the circle timeout are what end it")
        self.set_phase("CIRCLE")

    def enter_sysid(self):
        """The sysid box test (--sysid-arm): position steps along one arm off the nose from
        the hover point and back (hover_controller.StepReference), then HOVER and LAND."""
        import hover_controller as hc
        a = self.a
        step_cls = hc.StepReference
        if getattr(self, "_ctl_native", False):
            from seqlib.native_ctl import NativeStepReference as step_cls   # stage 3c of the C++ port
        self.sysid = step_cls(self.hover.p_ref, self.hover.yaw_ref, a.sysid_step_m, a.sysid_arm,
                                      a.sysid_hold_s, a.sysid_reps)
        s = self.sysid
        self._sysid_seg = -1
        self.log.event("info", f"sysid: arm {a.sysid_arm}, step {s.step_m:.2f} m, {s.hold_s:g} s a hold, "
                               f"{s.reps} out-and-back, from N {s.p0[0]:.2f} E {s.p0[1]:.2f} to "
                               f"N {s.p_out[0]:.2f} E {s.p_out[1]:.2f}, yaw held {math.degrees(s.yaw0):.1f} deg, "
                               f"{s.duration:.0f} s")
        self.set_phase("SYSID")

    def circle_view_check(self, circle, p_gate):
        """The latched gate (NED, from the pad) against the camera's field and the
        detector's range window from every point of the lap at --hover-alt. Logs the
        numbers; returns circle_gate_view's (ok, why, d)."""
        a = self.a
        cam = camera_field()
        dz_up = a.hover_alt - (-float(p_gate[2]))             # the lap's height above the opening centre
        if isinstance(self.gate_source, CameraGateSource):
            window = (self.gate_source.meas.range_min_m, self.gate_source.meas.range_max_m)
        else:
            window = (0.0, float("inf"))                      # the fake source has no window
        ok, why, d = circle_gate_view(circle, p_gate[:2], dz_up, cam, window, GATE_OPENING_HALF_M, GATE_RING_HALF_M)
        self.log.event("circle_view", f"the gate from round the lap ({cam['source']}, tilt {math.degrees(cam['tilt']):+.1f} deg): "
                                      f"range {d['r_min']:.1f}-{d['r_max']:.1f} m"
                                      + (f" (window {window[0]:.1f}-{window[1]:.1f})" if window[1] < float("inf") else "")
                                      + f", azimuth {d['az_min_deg']:+.0f}..{d['az_max_deg']:+.0f} deg off the nose, the opening "
                                        f"{d['el_bot_deg']:+.0f}..{d['el_top_deg']:+.0f} deg off the axis ({dz_up:+.2f} m above its "
                                        f"centre); the whole ring in frame on {d['ring_frac']:.0%} of the lap"
                                      + (": in view throughout" if ok else f" -- REFUSED: {why}"))
        return ok, why, d

    def enter_takeoff(self, now, z_up):
        a = self.a
        self.t_flying = now
        self.z_ref_up = max(0.0, z_up)
        self.law.reset(self.thr)
        pad_zupt = ""
        if self.est.n_pad_zupt:
            # TAKEOFF takes the throttle past the liftoff value: the per-tick rule ends the
            # pad ZUPT here (a ZUPT on a real climb would pin it into the accel bias and blind
            # the vz-based liftoff detection)
            self.est.on_pad = False
            p, v, _, _ = self.est.pose()
            pad_zupt = f"; pad ZUPT off after {self.est.n_pad_zupt} updates, |v| {np.linalg.norm(v):.2f} m/s"
        self.log.event("info", f"controller engaged at z_up {z_up:.2f} m, throttle {self.thr:.2f}; "
                               f"altitude source {'FC baro' if self.baro_alt() else 'ESKF'}"
                               f"{' corrected by the gate' if a.gate_source != 'none' else ''}; "
                               f"ESKF flight mode latches at liftoff{pad_zupt}")
        if self.hover is not None:
            p, v, eul, _ = self.est.pose()
            yaw = self.attitude(eul)[2]
            self.hover.reset(self.thr)
            self.hover.set_reference(p[:2], yaw)
            self.log.event("info", f"hover point N {p[0]:.2f} E {p[1]:.2f} m, yaw {math.degrees(yaw):.1f} deg; "
                                   f"rates commanded, roll/pitch from {a.att_source}, yaw from the ESKF")
            self.log.event("info", self.fc_yaw_note())
        self.set_phase("TAKEOFF")

    # ---------------------------------------------------------- finish ---
    def close_session(self):
        if self.tx is not None:
            try:
                self.tx.set_control(0.0, 0.0, 0.0, 0.0)
            except Exception:
                pass
            self.stop_stream("session end")
        if self.log is not None and self.log.is_open():
            self.end_reason = self.end_reason or "session ended with the run open"
            try:
                self.close_run()
            except Exception as e:
                print(f"[start_sequence] closing the run: {e!r}", file=sys.stderr)
        if self.gate_source is not None and hasattr(self.gate_source, "stop"):
            try:
                self.gate_source.stop()              # the detector process (CameraGateSource)
            except Exception:
                pass
        if self.camera is not None:
            try:
                self.camera.stop()
            except Exception:
                pass
        if self.poller is not None:
            self.poller.stop()
            print(f"poller: {self.poller.ticks} replies, {self.poller.timeouts} timeouts, "
                  f"IMU {self.poller.imu_n} samples", flush=True)
        if self.est is not None and hasattr(self.est, "close"):
            # --native-est: the inputs have stopped; the samples still queued are predicted and
            # their records published now, then the estimator's thread ends (the flown
            # Estimator queues nothing, and its lock is not taken here)
            with self.est.lock:
                pass
            self.est.close()
        if self.link is not None:
            self.link.close()
        if self.log is not None:
            self.set_phase("STOPPED")
        if getattr(self, "ros_bridge", None) is not None:
            self.ros_bridge.close()


from seqlib.args import _yaw_names, build_parser, config_json, course_a_h_max, course_gain_kwargs, drone_name, load_config, parse_args, parse_poll_hz  # noqa: E402,F401  (moved 2026-09-20)












def main(argv=None):
    # This file's docstring IS the --help epilog (the whole sequence, narrated),
    # so it has to be handed over: build_parser lives in seqlib.args now and its
    # own __doc__ is the parser's, not the sequence's.
    a = parse_args(argv, ap=build_parser(__doc__))
    if a.print_config:
        # nothing is opened: this is the resolution alone, for a caller to read back
        print(config_json(a))
        return 0
    if a.law == "course" and a.course_law == "se3":
        raise SystemExit("--course-law se3 is the ROS 2 graph's (guidance_node: tools/ros2/bundle.py and the launch "
                         "files); start_sequence.py has no se3 tracker")
    seq_cls = StartSequence
    if getattr(a, "native_seq", "off") == "on":
        # the sequencer in C++ (stage 6 of the port): the same class as the host of the C++ core
        from seqlib import native_seq
        seq_cls = native_seq.make_class(StartSequence)
    seq = seq_cls(a)

    def on_signal(signum, _frame):
        seq.stop_requested = True
        print(f"[start_sequence] signal {signum}: finishing (an engaged flight lands first)", flush=True)

    def on_stop(signum, _frame):
        # SIGINT (what `./run DRONE --stop` sent) = STOP, now: throttle 0 whatever the phase (owner, 2026-09-22 --
        # "stop should just always stop"). An explicit handler, because a detached child of a
        # non-interactive shell inherits SIGINT as SIG_IGN and Python then never raises
        # KeyboardInterrupt for it: the old Ctrl-C path could not be counted on there.
        seq.stop_requested = True
        if seq.log is not None:
            seq.kill(f"stop requested (signal {signum})")
            seq.end_reason = seq.end_reason or "stopped by --stop"
        print(f"[start_sequence] signal {signum}: STOP -- throttle 0", flush=True)
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_stop)
    if a.max_session_s > 0:
        threading.Timer(a.max_session_s, lambda: setattr(seq, "stop_requested", True)).start()

    code = 0
    try:
        seq.open_session()
        while not seq.stop_requested:
            more = seq.flight()
            if not more or not a.service:
                break
            if a.max_flights and len(seq.flights) >= a.max_flights:
                break
        if seq.poller is not None and seq.poller.error is not None:
            code = 2
        elif any(f["killed"] for f in seq.flights):
            code = 1
    except KeyboardInterrupt:
        if seq.log is not None:
            seq.kill("Ctrl-C")
            seq.end_reason = "Ctrl-C"
        code = 1
    finally:
        seq.close_session()
        for t in threading.enumerate():
            if isinstance(t, threading.Timer):
                t.cancel()
    return code


if __name__ == "__main__":
    import drone_identity
    try:
        sys.exit(main())
    except (drone_identity.DroneNotNamed, drone_identity.CalibrationMissing) as e:    # no default drone, no silent sim pinhole: one clear line
        sys.exit(f"start_sequence: {e}")
