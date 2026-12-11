#!/usr/bin/env python3
"""gate_slam.py -- build the course map (gate positions and yaws) from a flight, with no map.

The input is what a flight logs and nothing else: the FC's raw IMU, its roll and pitch, and the
detector's gate sightings in the body frame. The output is every opening's position and yaw, a
covariance, and the camera's tilt error. The survey map is read by `score` alone, after the solve.

    front end    an alpha-beta dead reckoner with online association. Gates are identical, so a
                 sighting is matched by where it lands in the world (`frontend`).
    back end     a batch least squares over keyframes and gates (`Problem`), on the sightings the
                 front end kept, then re-associated against its own solution and solved again.

The state, per keyframe: position, velocity and yaw. Roll and pitch are the FC's, held fixed: they
are gravity-anchored, and the gate sightings say little about them. Per gate: position and yaw.
Slow nuisances: an acceleration offset in the yaw-less level frame (a piecewise-constant random
walk, which is where the FC's tilt error goes), a yaw-rate bias, the baro's slow offset, and the
camera's pitch error. Nothing in the solve knows the course: every gate is found and placed from the
sightings alone. What it knows is about gates: they stand upright, the detector knows their size, two
are 1.2 m apart in plan unless one stands at least 1.3 m above the other, and such a stack is one frame
(rigid_stacks, on unless --free-stacks: its openings share a plan position and an axis from the second
pass, each keeping its height). It can take course knowledge only when given, in two forms, both off:
  * the gates' stand heights (`gate_heights`, --gate-heights): the first solve leaves the heights free,
    and only after it does each gate near a given height get a prior, so a height that has drifted
    cannot pick the wrong stand;
  * a course map as a prior on the gates (`prior_map`, --prior-map): the same way, from the second pass,
    each gate near one of the map's openings is held to it, the map turned and shifted onto the solve
    by four unknowns, so it holds the course's shape and never its tie to the start; --prior-seed also
    starts the front end from the openings. A map scored against the map it was given measures nothing.

Self-calibration: Gazebo's truth shows what limits the map. Perfect sightings through this solver
give 1.6 cm; real ones give 11 cm, repeatably, because a sighting past 12 m reads long by a repeatable
8-15 cm and the same line is flown every lap. So the range bias is a curve over range solved with the
map (`range_knots`). A camera yaw against the body (`sig_cam_yaw`) needs no such curve: the free heading
absorbs it and the map only turns as a whole, so it is left at 0 and exists to test that claim.

Consecutive fixes on a gate are not independent (lag-1 correlation 0.8-0.98, mapping-guidance.md),
so a sighting is weighted by how many others share its error: same gate within `tau_c` seconds, or
from nearly the same place (the pad). Without this the covariance is far too small.

Not done: bearing-only sightings (`v2+corners+mixed` carries the known centre error), and a range
scale, which only the IMU could observe.

A WALK (--walk RUN_DIR, Cfg `walk_cfg`, docs/runbooks/walk-the-course.md): the drone carried by hand, disarmed, with no map, logged with its
sightings. Three things differ from a flight, and each has its own switch:
    the fixes        re-solved from the logged corner pixels through the drone's own calibration (camera_measure.py), each with its own
                     covariance from the camera's geometry: every distance and orientation in the map comes through that file;
    roll and pitch   from the raw IMU, not the FC: a disarmed Betaflight runs its accelerometer correction at 10 x the gain (imuCalcKpGain,
                     imu_dcm_kp 0.25 -> 2.5, a 0.4 s time constant), so each footstep leans its attitude (`own_attitude`);
    the stops        standing still is a measurement: zero velocity (`stillness`, `zupt_sig`), and the front end does not dead-reckon through it.
The camera's tilt is free and wide (the pad's pitch needs a map), folded in exactly between passes.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay"))
from mapgate_final import final as mapgate_final      # noqa: E402  (the rule every scorer reads mapgate by)

G = 9.80665
ACC_1G = 512.0                # MSP_RAW_IMU counts per g (onboard/seqlib/consts.py)
GYRO_PER_DPS = 16.4           # MSP_RAW_IMU counts per deg/s
IMU_AXES = np.diag([1.0, -1.0, -1.0])   # board -> FRD, --imu-axes x,-y,-z


@dataclass
class Cfg:
    kf_dt: float = 0.1            # s, keyframes no closer than this
    max_gap: float = 0.5          # s, keyframes no further apart than this, sighting or not
    # IMU
    # sig_acc, sig_v0, sig_p0: doubled from the first guess by the disagreement between a flight's two
    # halves solved alone (0.143 to 0.100 m on 0185). That criterion does not read the survey.
    sig_acc: float = 1.0          # m/s^2, one 200 Hz sample after the FC's filter
    sig_v0: float = 0.06          # m/s per edge, the floor: the FC's tilt and lag
    sig_p0: float = 0.02          # m per edge
    sig_psi_rw: float = math.radians(0.3)    # rad/sqrt(s)
    bias_knot_s: float = 2.0
    sig_b_rw: float = 0.03        # m/s^2 per knot
    sig_b0: float = 0.5           # m/s^2
    wz_knot_s: float = 10.0
    sig_w_rw: float = math.radians(0.03)     # rad/s per knot
    sig_w0: float = math.radians(0.5)        # rad/s
    sig_baro: float = 0.15        # m, one reading
    sig_baro_rw: float = 0.10     # m per wz knot, its slow offset
    sig_baro0: float = 1.0        # m
    # a sighting
    sa0: float = 0.06             # m, along the ray, at zero range
    sa1: float = 0.01             # along the ray, per metre of range
    sc0: float = 0.02             # m, across the ray
    sc1: float = 0.006            # across the ray, per metre of range: 0.35 deg
    sn0: float = math.radians(1.5)     # the normal's yaw
    sn1: float = math.radians(0.15)    # per metre of range
    rn_max: float = 14.0          # m, no normal past this
    r_max: float = 20.0           # m, the detector's own trusted-range bound
    max_nz: float = 0.34          # sin 20 deg: the fusion's normal_tilted rule
    method_scale: dict = field(default_factory=lambda: {"hsv+solvepnp": 2.0, "hsv+partial": 1.5})
    tau_c: float = 0.5            # s, the correlation time
    same_place_m: float = 0.3     # m, closer than this is the same view
    huber: float = 2.5            # sigmas
    # gates
    # the course's stand heights, m above the floor, when they are known (PQ1's: 1.394 and 4.093, from the taped frame and stand).
    # Given, the map's heights are above that floor; () is no prior, and every height comes from the sightings, the IMU and the
    # baro, above the start (the first keyframe)
    gate_heights: tuple = ()
    sig_z: float | None = 0.03    # m, a given height's prior; None leaves the heights free even when given
    z_snap_m: float = 0.6         # m, a gate further than this from every known height stays free
    # a course map as a prior on the gates (--prior-map; docs/architecture/course-mapping.md, "A course map as a prior"). None, the
    # default, reads no map and changes nothing. Given, it is read in its own frame (a course map's: the start box, nose along
    # north) and tied to the solve's by a turn and a shift solved with everything else, so it holds the gates' SHAPE, never the
    # map's tie to the start. Off by default because the course being mapped may have moved: a prior pulls each gate back toward
    # where the map has it, and a map scored against the map it was given is not measured at all.
    prior_map: str | None = None
    prior_seed: bool = False      # the front end starts with a landmark at each of the map's openings (association and the count)
    prior_sig_m: float | None = 0.5       # m, a matched gate's position against the map's, each axis; None: no prior (a seed only)
    prior_sig_yaw: float = math.radians(5.0)   # rad, its axis against the map's
    prior_snap_m: float = 1.5     # m: after the fit, a gate further than this in plan from every opening takes no prior
    # a stack (two openings on one frame, as PQ1's 9t over 9b): two landmarks closer than merge_m in plan with at least STACK_DZ_M
    # between their heights, which merge_landmarks keeps apart. With rigid_stacks, the default since 2026-12-06 (--free-stacks turns
    # it off), from the second pass they share one plan position and one axis, each keeping its own height and its own direction
    # of travel (an axis has no sign until the path crosses it): a tie at stack_sig_m and stack_sig_yaw, stiff enough to be the one
    # frame they stand on. It is about gates, not a course: a stack is one frame wherever it stands.
    rigid_stacks: bool = True
    stack_sig_m: float = 0.001
    stack_sig_yaw: float = math.radians(0.05)
    sig_tilt: float = math.radians(2.0)
    sig_cam_yaw: float | None = None    # rad, the camera's yaw against the body; None holds it at 0
    range_knots: tuple = ()             # m, the range-bias curve's knots; () is no curve
    sig_range_bias: float = 0.3         # m, its prior
    # association
    assoc_m: float = 1.0          # m, plus assoc_frac x range
    assoc_frac: float = 0.1
    min_support_s: float = 1.0    # s, a landmark seen for less than this is dropped
    merge_m: float = 1.2          # m, two landmarks closer than this are one (not stacked ones)
    # a walk (walk_cfg): all off by default, so a flight solves as it always did
    zupt_sig: float | None = None    # m/s, zero velocity while the IMU says the drone is standing; None: not used
    fe_step: float | None = None     # s, the front end dead-reckons in steps no longer than this across a gap in the sightings
    max_speed: float | None = None   # m/s, nobody carries a drone faster than this: holds the dead reckoner down between sightings
    nz_level: bool = False           # the normal_tilted screen in the level frame: a carried drone is not level
    fold_tilt: bool = False          # the solved camera tilt folded into the sightings, exactly, between passes
    # what a pixel-derived covariance does not know: the attitude, the gate's build, the timing (m; m per m; rad)
    cam_sa0: float = 0.03
    cam_sc0: float = 0.02
    cam_sc1: float = 0.005
    cam_sn0: float = math.radians(1.0)


def walk_cfg():
    """The settings of a hand-carried walk. Set before any real walk has been solved: the synthetic walk in test_walk.py is all that has
    exercised them."""
    return Cfg(kf_dt=0.2, zupt_sig=0.02, fe_step=0.1, max_speed=2.5, nz_level=True, fold_tilt=True,
               sig_tilt=math.radians(8.0))                # the mount has read -2.2 in its file and flown at +1.3 (gollum); the pad cannot help here


# ---------------------------------------------------------------------------------- rotations
def rz(psi):
    psi = np.asarray(psi, float)
    c, s = np.cos(psi), np.sin(psi)
    r = np.zeros(psi.shape + (3, 3))
    r[..., 0, 0], r[..., 0, 1], r[..., 1, 0], r[..., 1, 1], r[..., 2, 2] = c, -s, s, c, 1.0
    return r


def rz_t_dpsi(psi):
    """d(Rz(psi)^T)/dpsi."""
    psi = np.asarray(psi, float)
    c, s = np.cos(psi), np.sin(psi)
    r = np.zeros(psi.shape + (3, 3))
    r[..., 0, 0], r[..., 0, 1], r[..., 1, 0], r[..., 1, 1] = -s, c, -c, -s
    return r


def level(roll, pitch):
    """R = Ry(pitch) Rx(roll), the level part of body-to-world (map_fusion.rot_level)."""
    roll, pitch = np.asarray(roll, float), np.asarray(pitch, float)
    cr, sr, cp, sp_ = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    r = np.zeros(roll.shape + (3, 3))
    r[..., 0, 0], r[..., 0, 1], r[..., 0, 2] = cp, sp_ * sr, sp_ * cr
    r[..., 1, 1], r[..., 1, 2] = cr, -sr
    r[..., 2, 0], r[..., 2, 1], r[..., 2, 2] = -sp_, cp * sr, cp * cr
    return r


def wrap(a):
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


def wrap_axis(a):
    """An axis has no sign: the difference of two, in [-90, 90) deg."""
    return (np.asarray(a, float) + math.pi / 2) % math.pi - math.pi / 2


# --------------------------------------------------------------------------------- the flight
@dataclass
class Flight:
    t_imu: np.ndarray
    f_b: np.ndarray               # specific force, FRD, m/s^2
    w_b: np.ndarray               # body rate, FRD, rad/s
    t_att: np.ndarray
    roll: np.ndarray              # rad
    pitch: np.ndarray             # rad, the filter's sign (the FC's is positive nose-down)
    sightings: pd.DataFrame       # t, r, z (body), n (body, 0 = none), method, reproj_px, ...
    t_motion: float = 0.0         # before this the drone is at rest on the pad
    t_alt: np.ndarray | None = None
    alt: np.ndarray | None = None   # m above the pad, the FC's baro altitude
    still: np.ndarray | None = None        # (n, 2) s, the windows the drone stood still in (a walk's); None: only the pad
    cam_offset: np.ndarray | None = None   # the lever arm the tilt is folded about (fold_tilt)
    notes: dict = field(default_factory=dict)


def in_windows(t, windows):
    """Which of the times t lie inside the sorted (n, 2) windows."""
    t = np.asarray(t, float)
    if windows is None or not len(windows):
        return np.zeros(t.shape, bool)
    i = np.searchsorted(windows[:, 0], t, side="right") - 1
    return (i >= 0) & (t <= windows[np.clip(i, 0, None), 1])


def _fixes(m):
    """A run's mapgate as the fixes the solve reads: one record per row (a late row's redo record stands for it,
    tools/replay/mapgate_final.py) and no GSC partial rows, which measure only some directions and carry no sign of it here."""
    m = mapgate_final(m)
    return m[~m.method.astype(str).str.startswith("amodal+gsc")].reset_index(drop=True)


def load_replay_baseline(case_dir):
    """A case of regression/baseline/: step_fc_reply is the raw FC stream, mapgate the sightings.

    mapgate's `gate` and `status` were decided against the survey map. They are kept under the
    names logged_gate and logged_status for an oracle run and for checking; nothing else reads them.
    """
    case_dir = Path(case_dir)
    r = pd.read_csv(case_dir / "step_fc_reply.csv.gz", dtype={"payload": str})
    imu = r[r.stream == "imu"].sort_values("t_sent").drop_duplicates("t_sent")
    v = np.array([struct.unpack("<9h", bytes.fromhex(p)[:18]) for p in imu.payload], float)
    f_b = (IMU_AXES @ (v[:, :3] * (G / ACC_1G)).T).T
    w_b = (IMU_AXES @ np.radians(v[:, 3:6] / GYRO_PER_DPS).T).T
    att = r[r.stream == "attitude"].sort_values("t_sent").drop_duplicates("t_sent")
    a = np.array([struct.unpack("<3h", bytes.fromhex(p)[:6]) for p in att.payload], float)

    al = r[r.stream == "altitude"].sort_values("t_sent").drop_duplicates("t_sent")
    alt = np.array([struct.unpack("<ih", bytes.fromhex(p)[:6])[0] for p in al.payload], float) / 100.0

    m = _fixes(pd.read_csv(case_dir / "mapgate.csv.gz"))
    ta, te = np.tan(np.radians(m.az_deg.values)), np.tan(np.radians(m.el_deg.values))
    x = m.range_m.values / np.sqrt(1.0 + ta ** 2 + te ** 2)
    s = pd.DataFrame({"t": m.t_cap.values, "r": m.range_m.values, "zx": x, "zy": x * ta, "zz": x * te,
                      "nx": m.nx.values, "ny": m.ny.values, "nz": m.nz.values, "method": m.method.values,
                      "reproj_px": m.reproj_px.values, "bearing": m.bearing.values.astype(bool),
                      "logged_gate": m.gate.astype(str).values, "logged_status": m.status.values})
    s = s.sort_values("t", kind="stable").reset_index(drop=True)

    # the first motion: the pad is at rest until the gyro or the accelerometer says otherwise
    w_mag = np.degrees(np.linalg.norm(w_b, axis=1))
    a_dev = np.abs(np.linalg.norm(f_b, axis=1) - np.median(np.linalg.norm(f_b[:400], axis=1)))
    moving = (np.convolve(w_mag > 5.0, np.ones(40) / 40, "same") > 0.5) | (np.convolve(a_dev > 1.0, np.ones(40) / 40, "same") > 0.5)
    t_imu = imu.t_sent.values
    t_motion = float(t_imu[np.argmax(moving)]) if moving.any() else float(t_imu[-1])
    return Flight(t_imu, f_b, w_b, att.t_sent.values, np.radians(a[:, 0] / 10.0), -np.radians(a[:, 1] / 10.0), s, t_motion,
                  al.t_sent.values, alt - alt[al.t_sent.values < t_motion].mean())


def load_run_csv(run_dir):
    """A run's csv/ directory: what onboard/export_aigplog.py writes for a flight, and
    tools/ros2/bag_to_csv.py for a ROS run. The same columns as the replay baseline's records."""
    d = Path(run_dir)

    def read(name):
        p = d / f"{name}.csv"
        return pd.read_csv(p if p.exists() else d / f"{name}.csv.gz")

    imu = read("fc_imu").sort_values("t_sent").drop_duplicates("t_sent")
    f_b = (IMU_AXES @ (imu[["ax", "ay", "az"]].values * (G / ACC_1G)).T).T
    w_b = (IMU_AXES @ np.radians(imu[["gx", "gy", "gz"]].values / GYRO_PER_DPS).T).T
    t_imu = imu.t_sent.values
    att = read("fc_attitude").sort_values("t_mono_s").drop_duplicates("t_mono_s")
    al = read("fc_altitude").sort_values("t_mono_s").drop_duplicates("t_mono_s")
    m = _fixes(read("mapgate"))
    ta, te = np.tan(np.radians(m.az_deg.values)), np.tan(np.radians(m.el_deg.values))
    x = m.range_m.values / np.sqrt(1.0 + ta ** 2 + te ** 2)
    s = pd.DataFrame({"t": m.t_cap.values, "r": m.range_m.values, "zx": x, "zy": x * ta, "zz": x * te,
                      "nx": m.nx.values, "ny": m.ny.values, "nz": m.nz.values, "method": m.method.values,
                      "reproj_px": m.reproj_px.values, "bearing": m.bearing.values.astype(bool),
                      "logged_gate": m.gate.astype(str).values, "logged_status": m.status.values})
    s = s.dropna(subset=["t", "r", "zx", "zy", "zz"]).sort_values("t", kind="stable").reset_index(drop=True)
    w_mag = np.degrees(np.linalg.norm(w_b, axis=1))
    a_dev = np.abs(np.linalg.norm(f_b, axis=1) - np.median(np.linalg.norm(f_b[:400], axis=1)))
    box = np.ones(40) / 40
    moving = (np.convolve(w_mag > 5.0, box, "same") > 0.5) | (np.convolve(a_dev > 1.0, box, "same") > 0.5)
    t_motion = float(t_imu[np.argmax(moving)]) if moving.any() else float(t_imu[-1])
    alt_t, alt = None, None
    if len(al) and np.ptp(al.alt_m.values) > 0.0:     # all zero without a baro (a simulated Betaflight): no reading, not a height of 0
        rest_alt = al.alt_m.values[al.t_mono_s.values < t_motion]
        alt_t, alt = al.t_mono_s.values, al.alt_m.values - (rest_alt.mean() if len(rest_alt) else 0.0)
    return Flight(t_imu, f_b, w_b, att.t_mono_s.values, np.radians(att.roll_deg.values), -np.radians(att.pitch_deg.values), s,
                  t_motion, alt_t, alt)


def stillness(t, f_b, w_b, min_s=0.8):
    """(n, 2) windows in which the IMU says the drone is standing: gyro under 3 deg/s and the accelerometer within 0.35 m/s^2 of its
    resting magnitude, for at least 90 % of a 0.4 s window, for at least min_s. Trimmed so a window never reaches into the motion."""
    dt = float(np.median(np.diff(t)))
    n = max(int(round(0.4 / dt)), 3)
    w = np.degrees(np.linalg.norm(w_b, axis=1))
    a = np.linalg.norm(f_b, axis=1)
    quiet = (w < 3.0) & (np.abs(a - np.median(a[:min(400, len(a))])) < 0.35)
    ok = np.convolve(quiet.astype(float), np.ones(n) / n, "same") >= 0.9
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    out = []
    for i0, i1 in zip(edges[::2], edges[1::2]):
        t0, t1 = t[i0] + 0.1, t[i1 - 1] - 0.1
        if t1 - t0 >= min_s:
            out.append((t0, t1))
    return np.array(out, float).reshape(-1, 2)


def own_attitude(t, f_b, w_b, rest, tau=3.0):
    """Roll and pitch from the raw IMU, run forward and backward and averaged, so the correction has no lag (the solve is offline).

    The gyro carries the attitude and the accelerometer holds it to gravity over `tau` seconds: long against a footstep (2 Hz, so down
    by a factor of 40), where a disarmed Betaflight's 0.4 s is not. Samples more than 0.1 g off 1 g do not correct it, as Betaflight's own gate."""
    wb0 = w_b[rest].mean(axis=0) if rest.sum() > 50 else np.zeros(3)
    g_mag = float(np.median(np.linalg.norm(f_b[rest], axis=1))) if rest.sum() > 50 else G
    w = (w_b - wb0).tolist()
    fx = f_b.tolist()
    dts = np.diff(t).tolist()

    def run(order, sign, g0):
        out = np.zeros((len(t), 3))
        gx, gy, gz = g0
        for k in order:
            wx, wy, wz = w[k]
            if sign > 0 and k > 0:
                dt = dts[k - 1]
            elif sign < 0 and k < len(dts):
                dt = dts[k]
            else:
                dt = 0.0
            # d(g_body)/dt = -w x g
            cx, cy, cz = wy * gz - wz * gy, wz * gx - wx * gz, wx * gy - wy * gx
            gx, gy, gz = gx - sign * dt * cx, gy - sign * dt * cy, gz - sign * dt * cz
            ax, ay, az = fx[k]
            na = math.sqrt(ax * ax + ay * ay + az * az)
            if abs(na - g_mag) < 0.1 * g_mag and na > 0.0:
                b = dt / tau
                gx, gy, gz = gx + b * (-ax / na - gx), gy + b * (-ay / na - gy), gz + b * (-az / na - gz)
            n = math.sqrt(gx * gx + gy * gy + gz * gz)
            gx, gy, gz = gx / n, gy / n, gz / n
            out[k] = gx, gy, gz
        return out

    start = -f_b[rest].mean(axis=0) if rest.sum() > 50 else -f_b[0]
    start = start / np.linalg.norm(start)
    fwd = run(range(len(t)), 1.0, start)
    bwd = run(range(len(t) - 1, -1, -1), -1.0, fwd[-1])
    g = fwd + bwd
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    return np.arctan2(g[:, 1], g[:, 2]), np.arcsin(np.clip(-g[:, 0], -1.0, 1.0))


def first_motion(t, f_b, w_b, t_coarse, lead_s=2.0, smooth_s=0.5, w_tol_dps=0.3, a_tol=0.15):
    """When a walk's drone first leaves the pad, found finely: the gyro or the accelerometer, smoothed over smooth_s, more than w_tol_dps
    or a_tol (m/s^2) from what it read over the first lead_s, where a walk starts standing. Looked for only before t_coarse, the coarse
    test's moment (a rate over 5 deg/s, or a jolt of 1 m/s^2). A slow first lift or turn passes that test seconds late, and the gyro's
    bias is its mean before the motion (Imu), so a late moment takes the turn for a bias: 0.13 deg/s of yaw on tools/slam/tracks.py's
    figure8, where the first leg is 20 m and turns 47 deg as it starts, and the front end's heading then walked 25 deg off in 3 minutes
    (2026-11-28). On a still pad the smoothed readings stay within a tenth of the tolerances. Nothing found: t_coarse."""
    i_lead = int(np.searchsorted(t, t[0] + lead_s))
    i_end = int(np.searchsorted(t, t_coarse))
    if i_lead < 20 or i_end <= i_lead:
        return t_coarse
    dt = float(np.median(np.diff(t)))
    n = max(int(round(smooth_s / dt)), 3)
    box = np.ones(n) / n
    w0, f0 = np.median(w_b[:i_lead], axis=0), np.median(f_b[:i_lead], axis=0)
    ws = np.stack([np.convolve(w_b[:i_end, k] - w0[k], box, "same") for k in range(3)], 1)
    fs = np.stack([np.convolve(f_b[:i_end, k] - f0[k], box, "same") for k in range(3)], 1)
    off = (np.degrees(np.linalg.norm(ws, axis=1)) > w_tol_dps) | (np.linalg.norm(fs, axis=1) > a_tol)
    off[:i_lead] = False
    hit = np.flatnonzero(off)
    return float(t[hit[0]]) if len(hit) else t_coarse


def load_walk(run_dir, camera=None, fc_attitude=False, sigma_px=1.0):
    """A hand-carried walk's run directory: the IMU, the baro, and every sighting re-solved from its corner pixels.

    The calibration is the one the drone ran on, as it logged it; `camera` (a camera_intrinsics.json) solves the same pixels
    through another. A sighting with no corners is left out, so every distance and orientation in the map came through that file."""
    import camera_measure as cm

    d = Path(run_dir)
    csv_dir = d / "csv"
    if not csv_dir.exists():
        if not (d / "flight.aigplog").exists():
            raise FileNotFoundError(f"{d}: no csv/ and no flight.aigplog")
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "onboard"))
        import export_aigplog
        export_aigplog.main([str(d / "flight.aigplog")])

    def read(name):
        p = csv_dir / f"{name}.csv"
        return pd.read_csv(p if p.exists() else csv_dir / f"{name}.csv.gz")

    missing = [n for n in ("fc_imu", "walk_camera", "walk_sight") if not any((csv_dir / f"{n}{e}").exists() for e in (".csv", ".csv.gz"))]
    if missing:
        raise FileNotFoundError(f"{d}: not a walk's log, no {missing} (docs/runbooks/walk-the-course.md, Recording a walk)")
    rec = read("walk_camera").iloc[0]
    logged = cm.Camera.from_json(str(rec.calibration_json), f"{rec.drone}: {rec.calibration_path}")
    cam = cm.Camera.from_file(camera) if camera else logged
    tap = int(rec.tap_width) or logged.width
    if cam.width != logged.width:
        raise cm.CameraError(f"{camera}: calibrated at {cam.width} px, the walk's camera at {logged.width} px")
    at_tap = cam.scaled(tap)

    imu = read("fc_imu").sort_values("t_sent").drop_duplicates("t_sent")
    f_b = (IMU_AXES @ (imu[["ax", "ay", "az"]].values * (G / ACC_1G)).T).T
    w_b = (IMU_AXES @ np.radians(imu[["gx", "gy", "gz"]].values / GYRO_PER_DPS).T).T
    t_imu = imu.t_sent.values

    w_mag = np.degrees(np.linalg.norm(w_b, axis=1))
    a_dev = np.abs(np.linalg.norm(f_b, axis=1) - np.median(np.linalg.norm(f_b[:400], axis=1)))
    box = np.ones(40) / 40
    moving = (np.convolve(w_mag > 5.0, box, "same") > 0.5) | (np.convolve(a_dev > 1.0, box, "same") > 0.5)
    t_motion = float(t_imu[np.argmax(moving)]) if moving.any() else float(t_imu[-1])
    t_motion = first_motion(t_imu, f_b, w_b, t_motion)
    rest = t_imu < t_motion - 1.0

    att = read("fc_attitude").sort_values("t_mono_s").drop_duplicates("t_mono_s")
    fc_roll, fc_pitch = np.radians(att.roll_deg.values), -np.radians(att.pitch_deg.values)
    roll, pitch = own_attitude(t_imu, f_b, w_b, rest)

    alt_t, alt = None, None
    try:
        al = read("fc_altitude").sort_values("t_mono_s").drop_duplicates("t_mono_s")
    except FileNotFoundError:
        al = None
    if al is not None and len(al) and np.ptp(al.alt_m.values) > 0.0:     # all zero without a baro
        rest_alt = al.alt_m.values[al.t_mono_s.values < t_motion]
        alt_t, alt = al.t_mono_s.values, al.alt_m.values - (rest_alt.mean() if len(rest_alt) else 0.0)

    w = read("walk_sight")
    m = cm.measure_rows(w, at_tap, sigma_px=sigma_px)
    agree = cm.agreement(w, m)
    ok = m.solved.to_numpy(bool) & (w.trusted.to_numpy() > 0)
    keep = m[ok].reset_index(drop=True)
    src = w[ok].reset_index(drop=True)
    s = pd.DataFrame({"t": src.t_cap.values, "r": keep.r.values, "zx": keep.zx.values, "zy": keep.zy.values, "zz": keep.zz.values,
                      "nx": keep.cam_nx.values, "ny": keep.cam_ny.values, "nz": keep.cam_nz.values, "method": src.method.values,
                      "reproj_px": keep.cam_reproj_px.values, "bearing": np.zeros(len(keep), bool), "logged_gate": "", "logged_status": "",
                      "sig_yaw": keep.sig_yaw.values})
    for name in cm.COV:
        s[name] = keep[name].values
    s = s.sort_values("t", kind="stable").reset_index(drop=True)

    still = stillness(t_imu, f_b, w_b)
    notes = dict(camera=dict(source=cam.source, sha256=cam.sha256, drone=str(rec.drone), logged_sha256=str(rec.calibration_sha256),
                             fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, image_width=cam.width, tap_width=tap,
                             tilt_file_deg=math.degrees(cam.tilt_rad), reprojected=camera is None, detector=str(rec.detector)),
                 sightings_logged=len(w), sightings_with_corners=int(m.solved.sum()), sightings_used=len(s), agreement=agree,
                 still_windows=len(still), still_s=float((still[:, 1] - still[:, 0]).sum()) if len(still) else 0.0,
                 attitude="fc" if fc_attitude else "imu",
                 fc_minus_imu_deg=dict(roll_rms=float(np.degrees(np.sqrt(np.mean((np.interp(t_imu, att.t_mono_s.values, fc_roll) - roll) ** 2)))),
                                       pitch_rms=float(np.degrees(np.sqrt(np.mean((np.interp(t_imu, att.t_mono_s.values, fc_pitch) - pitch) ** 2))))))
    t_att, r_use, p_use = (att.t_mono_s.values, fc_roll, fc_pitch) if fc_attitude else (t_imu, roll, pitch)
    return Flight(t_imu, f_b, w_b, t_att, r_use, p_use, s, t_motion, alt_t, alt, still=still, cam_offset=at_tap.offset_body, notes=notes)


class Imu:
    """The IMU integrated once over the whole flight on the gyro's own yaw, so that any edge's
    preintegration is a difference of cumulative integrals. Yaw is the integral of the yaw rate."""

    def __init__(self, fl):
        self.t = fl.t_imu
        roll = np.interp(self.t, fl.t_att, fl.roll)
        pitch = np.interp(self.t, fl.t_att, fl.pitch)
        rest = self.t < fl.t_motion - 1.0
        self.wb0 = fl.w_b[rest].mean(axis=0) if rest.sum() > 50 else np.zeros(3)
        w = fl.w_b - self.wb0
        wz = (w[:, 1] * np.sin(roll) + w[:, 2] * np.cos(roll)) / np.cos(pitch)
        dt = np.diff(self.t)
        self.psi = np.r_[0.0, np.cumsum(0.5 * (wz[1:] + wz[:-1]) * dt)]
        f_l = np.einsum("nij,nj->ni", level(roll, pitch), fl.f_b)
        rest_f = np.median(f_l[rest], axis=0) if rest.sum() > 50 else np.array([0.0, 0.0, -G])
        self.gravity = -rest_f        # what the pad reads: the accelerometer's own 1 g and offset
        a = np.einsum("nij,nj->ni", rz(self.psi), f_l) + np.array([0.0, 0.0, np.linalg.norm(self.gravity)])
        a[:, :2] -= np.einsum("nij,j->ni", rz(self.psi)[:, :2, :2], (rest_f + np.array([0, 0, np.linalg.norm(self.gravity)]))[:2])
        self.a = a
        cv = np.zeros_like(a)
        cv[1:] = np.cumsum(0.5 * (a[1:] + a[:-1]) * dt[:, None], axis=0)
        cp = np.zeros_like(a)
        cp[1:] = np.cumsum(0.5 * (cv[1:] + cv[:-1]) * dt[:, None], axis=0)
        self.cv, self.cp = cv, cp

    def _at(self, c, t):
        return np.c_[np.interp(t, self.t, c[:, 0]), np.interp(t, self.t, c[:, 1]), np.interp(t, self.t, c[:, 2])]

    def psi_at(self, t):
        return np.interp(t, self.t, self.psi)

    def edges(self, t0, t1):
        """(dv, dp, dpsi) from t0 to t1, each in the frame of the yaw at t0."""
        t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
        v0, v1, p0, p1 = self._at(self.cv, t0), self._at(self.cv, t1), self._at(self.cp, t0), self._at(self.cp, t1)
        psi0 = self.psi_at(t0)
        rt = np.swapaxes(rz(psi0), -1, -2)
        dt = (t1 - t0)[:, None]
        dv = np.einsum("nij,nj->ni", rt, v1 - v0)
        dp = np.einsum("nij,nj->ni", rt, p1 - p0 - v0 * dt)
        return dv, dp, self.psi_at(t1) - psi0


# --------------------------------------------------------------------------- usable sightings
def usable(fl, cfg):
    """The ranged fixes, screened on nothing but what the detector itself reports."""
    s = fl.sightings
    has_n = np.sqrt(s.nx ** 2 + s.ny ** 2 + s.nz ** 2) > 0.5
    nz = s.nz
    if cfg.nz_level:
        rl = level(np.interp(s.t.values, fl.t_att, fl.roll), np.interp(s.t.values, fl.t_att, fl.pitch))
        nz = pd.Series(rl[:, 2, 0] * s.nx.values + rl[:, 2, 1] * s.ny.values + rl[:, 2, 2] * s.nz.values, index=s.index)
    ok = (~s.bearing) & (s.r <= cfg.r_max) & (s.r > 0.3) & ~(has_n & (nz.abs() > cfg.max_nz))
    return s[ok].reset_index(drop=True)


def sigmas(s, cfg):
    scale = s.method.map(cfg.method_scale).fillna(1.0).values
    r = s.r.values
    return (cfg.sa0 + cfg.sa1 * r) * scale, (cfg.sc0 + cfg.sc1 * r) * scale


# -------------------------------------------------------------------------------- the front end
@dataclass
class FrontEnd:
    t: np.ndarray                 # the frames
    p: np.ndarray
    v: np.ndarray
    psi: np.ndarray
    landmarks: np.ndarray         # (n, 3)
    label: np.ndarray             # per usable sighting: its landmark, -1 for none


SEED_W = 1.0      # a seeded landmark's weight in the front end's running mean: one sighting of 1 m sigma, so the first real one moves it
STACK_DZ_M = 1.3  # m: two landmarks closer than merge_m in plan are one gate seen twice, unless this far apart in height: a stack


def stacked_pairs(gates, cfg):
    """(k, 2) landmark pairs that are a stack: closer than cfg.merge_m in plan, at least STACK_DZ_M apart in height (merge_landmarks'
    own rule, the other side of it). A triple stack gives each of its three pairs."""
    g = np.asarray(gates, float)
    return np.array([(a, b) for a in range(len(g)) for b in range(a + 1, len(g))
                     if np.linalg.norm(g[a, :2] - g[b, :2]) < cfg.merge_m and abs(g[a, 2] - g[b, 2]) >= STACK_DZ_M], int).reshape(-1, 2)


def frontend(fl, s, imu, cfg, oracle=False, seeds=None):
    """Dead reckoning on the IMU, corrected by the landmarks seen so far, with landmarks made as they
    appear. It only has to be good enough for association and for the back end's first iterate.
    `oracle` takes the labels the flight logged against the survey map, to measure what association costs.
    `seeds` (names, (m, 3) positions in the start's frame; --prior-seed): landmarks to start from, each weighed as SEED_W. One never
    seen keeps no sighting and is dropped with the rest of the briefly seen; a sighting near none still makes a new landmark."""
    frames = np.unique(s.t.values)
    if cfg.zupt_sig is not None and len(frames) and fl.still is not None and len(fl.still) and fl.still[0, 0] < frames[0]:
        # a walk starts standing on the pad: the first keyframe is there even when no gate is in sight from it, so the map's origin is the
        # pad (to_map) and the gauge's zero velocity is true. Started at the first sighting instead, a walk whose start sees no gate pins
        # the drone still while it is being carried, and the whole map lands 20 cm off the pad (tools/slam/tracks.py stacks, 2026-11-28)
        frames = np.r_[fl.still[0, 0], frames]
    if cfg.fe_step:                          # stepped across a gap in the sightings, so the speed limit has something to hold
        gaps = np.flatnonzero(np.diff(frames) > 1.5 * cfg.fe_step)
        fill = [np.arange(frames[g] + cfg.fe_step, frames[g + 1] - 0.5 * cfg.fe_step, cfg.fe_step) for g in gaps]
        frames = np.unique(np.concatenate([frames, *fill])) if fill else frames   # not np.r_[a, *b]: 3.11 syntax, the team's env is 3.10
    p, v = np.zeros(3), np.zeros(3)
    idx = {f: i for f, i in zip(frames, range(len(frames)))}
    rows = [[] for _ in frames]
    for i, f in enumerate(s.t.values):
        rows[idx[f]].append(i)
    lm_p, lm_w, lm_hits, lm_names = [], [], [], []
    if seeds is not None and not oracle:
        for name, pos in zip(*seeds):
            lm_p.append(np.asarray(pos, float).copy())
            lm_w.append(SEED_W)
            lm_hits.append(0)
            lm_names.append(str(name))
    label = -np.ones(len(s), int)
    out_p, out_v, out_psi = np.zeros((len(frames), 3)), np.zeros((len(frames), 3)), np.zeros(len(frames))
    z = s[["zx", "zy", "zz"]].values
    roll = np.interp(frames, fl.t_att, fl.roll)
    pitch = np.interp(frames, fl.t_att, fl.pitch)
    rl = level(roll, pitch)
    sa, _ = sigmas(s, cfg)
    alpha, beta = 0.25, 0.05

    for k, tf in enumerate(frames):
        if k:
            dv, dp, _ = imu.edges(np.array([frames[k - 1]]), np.array([tf]))
            dt = tf - frames[k - 1]
            at_rest = tf < fl.t_motion or bool(in_windows(tf, fl.still))
            r_prev = rz(imu.psi_at(frames[k - 1]))
            if at_rest:
                v = np.zeros(3)
            else:
                p = p + v * dt + r_prev @ dp[0]
                v = v + r_prev @ dv[0]
                if cfg.max_speed:
                    sp_ = float(np.linalg.norm(v[:2]))
                    if sp_ > cfg.max_speed:
                        v[:2] *= cfg.max_speed / sp_
                if fl.alt is not None:           # the vertical is the baro's, gates or no gates
                    e_z = -float(np.interp(tf, fl.t_alt, fl.alt)) - p[2]
                    p[2] += 0.2 * e_z
                    v[2] += 0.05 * e_z / max(dt, cfg.fe_step or 1e-3)
        psi = imu.psi_at(tf)
        r_wb = rz(psi) @ rl[k]
        hits = []
        for i in rows[k]:
            w = r_wb @ z[i]
            q = p + w
            if oracle:
                if s.logged_status.values[i] not in ("matched",):
                    continue
                name = s.logged_gate.values[i]
                j = lm_names.index(name) if name in lm_names else -1
            else:
                best, j = 1e9, -1
                for c, lp in enumerate(lm_p):
                    d = np.linalg.norm(lp - q)
                    if d < best:
                        best, j = d, c
                if best > cfg.assoc_m + cfg.assoc_frac * s.r.values[i]:
                    j = -1
            if j < 0:
                # a new landmark: taken where it lands now
                lm_p.append(q.copy())
                lm_w.append(1.0 / sa[i] ** 2)
                lm_hits.append(0)
                lm_names.append(s.logged_gate.values[i] if oracle else str(len(lm_names)))
                j = len(lm_p) - 1
            hits.append((i, j, w))
        taken = {}
        for i, j, w in hits:
            if j not in taken or sa[i] < sa[taken[j][0]]:
                taken[j] = (i, w)
        ep = []
        for j, (i, w) in taken.items():
            label[i] = j
            lm_hits[j] += 1
            if lm_hits[j] > 10:
                ep.append((lm_p[j] - w) - p)
            wi = 1.0 / sa[i] ** 2
            q = p + w
            lm_p[j] = (lm_p[j] * lm_w[j] + q * wi) / (lm_w[j] + wi)
            lm_w[j] = min(lm_w[j] + wi, 2e4)
        if ep and tf >= fl.t_motion:
            e = np.mean(ep, axis=0)
            if fl.alt is not None:
                e[2] = 0.0
            dt = tf - frames[k - 1] if k else 0.03
            p = p + alpha * e
            v = v + beta * e / max(dt, cfg.fe_step or 1e-3)
        out_p[k], out_v[k], out_psi[k] = p, v, psi
    return FrontEnd(frames, out_p, out_v, out_psi, np.array(lm_p), label)


# --------------------------------------------------------------------------------- the back end
class Problem:
    """min sum ||r||^2 over keyframes, gates and the slow nuisances. See the module docstring."""

    def __init__(self, fl, imu, cfg, t_kf, p0, v0, psi0, s, label, gates0, prior=None, tie_stacks=False):
        """`prior` (names, (m, 3) openings and (m,) axis yaws in the course map's frame; run() gives it from the second pass, when
        cfg.prior_sig_m is set): each gate within cfg.prior_snap_m of an opening, after the fit that takes the map onto gates0,
        is held to that opening as the map has it, turned and shifted by four unknowns solved here (`prior_turn`).
        `tie_stacks` (run() from the second pass, with cfg.rigid_stacks): each stack in gates0 (stacked_pairs) shares one plan position
        and one axis, started from their sighting-weighted plan mean and their axis mean."""
        self.fl, self.imu, self.cfg = fl, imu, cfg
        self.t = np.asarray(t_kf, float)
        K = self.K = len(self.t)
        keep = (label >= 0) & np.isin(s.t.values, self.t)
        self.s = s[keep].reset_index(drop=True)
        self.label = label[keep]
        self.G = len(gates0)
        kidx = np.searchsorted(self.t, self.s.t.values)
        self.kidx = kidx
        roll = np.interp(self.t, fl.t_att, fl.roll)
        pitch = np.interp(self.t, fl.t_att, fl.pitch)
        self.rl = level(roll, pitch)

        # IMU edges
        self.dv, self.dp, self.dpsi = imu.edges(self.t[:-1], self.t[1:])
        self.edt = np.diff(self.t)
        self.sig_v = np.sqrt(cfg.sig_v0 ** 2 + cfg.sig_acc ** 2 * self.edt * 0.005)
        self.sig_p = np.sqrt(cfg.sig_p0 ** 2 + (self.sig_v * self.edt) ** 2 / 3.0)
        self.sig_psi = cfg.sig_psi_rw * np.sqrt(self.edt)
        self.bk = ((self.t[:-1] - self.t[0]) / cfg.bias_knot_s).astype(int)
        self.B = int(self.bk.max()) + 1
        self.wk = ((self.t[:-1] - self.t[0]) / cfg.wz_knot_s).astype(int)
        self.W = int(self.wk.max()) + 1

        # sightings, in the ray's own basis
        z = self.s[["zx", "zy", "zz"]].values
        self.z = z
        u = z / np.linalg.norm(z, axis=1, keepdims=True)
        a = np.where(np.abs(u[:, [2]]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]))
        v1 = np.cross(u, a)
        v1 /= np.linalg.norm(v1, axis=1, keepdims=True)
        v2 = np.cross(u, v1)
        sa, sc = sigmas(self.s, cfg)
        self.nw = self._correlated(p0)
        infl = np.sqrt(self.nw)
        self.Q = np.stack([u / (sa * infl)[:, None], v1 / (sc * infl)[:, None], v2 / (sc * infl)[:, None]], axis=1)
        measured = "cxx" in self.s.columns
        if measured:
            # the fix's own covariance from the camera's geometry, plus what the pixels cannot know, whitened
            c = self.s[["cxx", "cxy", "cxz", "cxy", "cyy", "cyz", "cxz", "cyz", "czz"]].to_numpy(float).reshape(-1, 3, 3)
            r = np.linalg.norm(z, axis=1)
            along = np.einsum("ni,nj->nij", u, u)
            across = np.eye(3)[None] - along
            c = c + cfg.cam_sa0 ** 2 * along + ((cfg.cam_sc0 ** 2 + (cfg.cam_sc1 * r) ** 2)[:, None, None]) * across
            self.Q = np.linalg.inv(np.linalg.cholesky(c * self.nw[:, None, None]))

        # the normal's yaw in the level frame
        n = self.s[["nx", "ny", "nz"]].values
        has = (np.linalg.norm(n, axis=1) > 0.5) & (self.s.r.values <= cfg.rn_max)
        self.ni = np.flatnonzero(has)
        nl = np.einsum("nij,nj->ni", self.rl[self.kidx[self.ni]], n[self.ni])
        self.n_alpha = np.arctan2(nl[:, 1], nl[:, 0])
        self.sig_n = (cfg.sn0 + cfg.sn1 * self.s.r.values[self.ni]) * infl[self.ni]
        if measured:
            self.sig_n = np.sqrt(self.s.sig_yaw.values[self.ni] ** 2 + cfg.cam_sn0 ** 2) * infl[self.ni]

        # zero velocity at the keyframes the drone stood still in
        self.zi = np.flatnonzero(in_windows(self.t, fl.still)) if cfg.zupt_sig is not None else np.zeros(0, int)

        # the baro, twice a second, against its own slow offset
        self.bi = np.zeros(0, int)
        if fl.alt is not None:
            grid = np.arange(self.t[0], self.t[-1], 0.5)
            self.bi = np.unique(np.clip(np.searchsorted(self.t, grid), 0, K - 1))
            self.bz = -np.interp(self.t[self.bi], fl.t_alt, fl.alt)
            self.bk_alt = np.clip(((self.t[self.bi] - self.t[0]) / cfg.wz_knot_s).astype(int), 0, self.W - 1)

        # a course map as a prior: which gate is held to which opening, by where gates0 lies after the map is fitted onto it
        self.npr, self.pr_g, self.pr_names, self.pr_P, self.pr_Y, pr_x0 = 0, np.zeros(0, int), [], np.zeros((0, 3)), np.zeros(0), None
        if prior is not None and cfg.prior_sig_m is not None and self.G:
            names, P, Y = prior
            P, Y = np.asarray(P, float), np.asarray(Y, float)
            _, ia, ib, rr, t, th, q = align_plan(np.asarray(gates0, float), P)
            near = np.linalg.norm(q[ia, :2] - P[ib, :2], axis=1) < cfg.prior_snap_m
            ia, ib = ia[near], ib[near]
            if len(ia) >= 2:
                # the map onto the solve: q = Rz(turn) P + shift; heights by the median difference (a map's are above its floor)
                r2, _, t2, _ = fit_plan(P[ib, :2], np.asarray(gates0, float)[ia, :2])
                d0 = float(np.median(np.asarray(gates0, float)[ia, 2] - P[ib, 2]))
                self.npr = 4
                self.pr_g, self.pr_P, self.pr_Y = ia.astype(int), P[ib], Y[ib]
                self.pr_names = [str(names[j]) for j in ib]
                pr_x0 = np.array([math.atan2(r2[1, 0], r2[0, 0]), t2[0], t2[1], d0])

        self.knots = np.array(cfg.range_knots, float)
        self.nk = len(self.knots)
        self.n = 7 * K + 3 * self.B + 2 * self.W + 4 * self.G + self.npr + 2 + self.nk
        self.rw = self._range_weights(self.s.r.values)
        self.x = np.zeros(self.n)
        self.x[self.ip(0):self.ip(0) + 3 * K] = np.asarray(p0).ravel()
        self.x[self.iv(0):self.iv(0) + 3 * K] = np.asarray(v0).ravel()
        self.x[self.ipsi(0):self.ipsi(0) + K] = np.asarray(psi0)
        self.x[self.ig(0):self.ig(0) + 3 * self.G] = np.asarray(gates0).ravel()
        self._init_gate_yaws()
        if self.npr:
            self.x[self.ipr:self.ipr + 4] = pr_x0

        # stacks tied into one frame: started on the tie, so the first step need not close it
        self.stk = stacked_pairs(gates0, cfg) if (tie_stacks and cfg.rigid_stacks) else np.zeros((0, 2), int)
        if len(self.stk):
            parent = list(range(self.G))

            def root(a):
                while parent[a] != a:
                    a = parent[a]
                return a
            for a, b in self.stk:
                parent[root(b)] = root(a)
            n_s = np.array([(self.label == g).sum() + 1.0 for g in range(self.G)])
            for r in {root(a) for a in range(self.G)}:
                members = [a for a in range(self.G) if root(a) == r]
                if len(members) < 2:
                    continue
                gp = self.x[self.ig(0):self.ig(0) + 3 * self.G].reshape(self.G, 3)
                w = n_s[members] / n_s[members].sum()
                gp[members, :2] = (gp[members, :2] * w[:, None]).sum(axis=0)
                y = self.x[self.igy(np.array(members))]
                self.x[self.igy(np.array(members))] = 0.5 * math.atan2((w * np.sin(2 * y)).sum(), (w * np.cos(2 * y)).sum())

        # the height each gate's prior holds it to, by where it is now
        self.zprior = None
        if cfg.sig_z is not None and len(cfg.gate_heights):
            h = np.array(cfg.gate_heights)
            up = -np.asarray(gates0)[:, 2]
            near = np.argmin(np.abs(up[:, None] - h[None, :]), axis=1)
            self.zprior = -h[near]
            self.zheld = np.flatnonzero(np.abs(up - h[near]) <= cfg.z_snap_m)

    def ip(self, i): return 3 * i
    def iv(self, i): return 3 * self.K + 3 * i
    def ipsi(self, i): return 6 * self.K + i
    def ib(self, k): return 7 * self.K + 3 * k
    def iw(self, k): return 7 * self.K + 3 * self.B + k
    def ibz(self, k): return 7 * self.K + 3 * self.B + self.W + k
    def ig(self, g): return 7 * self.K + 3 * self.B + 2 * self.W + 3 * g
    def igy(self, g): return 7 * self.K + 3 * self.B + 2 * self.W + 3 * self.G + g
    @property
    def ipr(self): return 7 * self.K + 3 * self.B + 2 * self.W + 4 * self.G     # the prior's turn, then its N, E, D shift (npr 4)
    @property
    def itilt(self): return self.n - 1
    @property
    def icy(self): return self.n - 2
    def irb(self, k): return self.n - 2 - self.nk + k

    def _range_weights(self, r):
        """(n, nk): the hat functions of the range-bias curve at each range, clamped at its ends."""
        w = np.zeros((len(r), self.nk))
        if not self.nk:
            return w
        x = np.clip(r, self.knots[0], self.knots[-1])
        j = np.clip(np.searchsorted(self.knots, x) - 1, 0, self.nk - 2)
        f = (x - self.knots[j]) / (self.knots[j + 1] - self.knots[j])
        i = np.arange(len(r))
        w[i, j], w[i, j + 1] = 1.0 - f, f
        return w

    @property
    def cam_yaw(self):
        return float(self.x[self.icy])

    @property
    def range_bias(self):
        return self.x[self.irb(0):self.irb(0) + self.nk]

    def corrected(self, z, r):
        """The sighting's body vector after the self-calibration."""
        zc = z + self.x[self.itilt] * np.cross(np.array([0.0, 1.0, 0.0]), z) + self.x[self.icy] * np.cross(np.array([0.0, 0.0, 1.0]), z)
        if self.nk:
            u = z / np.linalg.norm(z, axis=1, keepdims=True)
            zc = zc - u * (self._range_weights(r) @ self.range_bias)[:, None]
        return zc

    def _correlated(self, p0):
        """How many sightings share each one's error, itself included."""
        cfg = self.cfg
        n = np.ones(len(self.s))
        t = self.s.t.values
        pos = np.asarray(p0)[self.kidx]
        for g in np.unique(self.label):
            i = np.flatnonzero(self.label == g)
            tg, pg = t[i], pos[i]
            near_t = np.abs(tg[:, None] - tg[None, :]) < cfg.tau_c
            near_p = np.linalg.norm(pg[:, None, :] - pg[None, :, :], axis=2) < cfg.same_place_m
            n[i] = (near_t | near_p).sum(axis=1)
        return n

    def _init_gate_yaws(self):
        psi = self.x[self.ipsi(0):self.ipsi(0) + self.K]
        for g in range(self.G):
            i = self.label[self.ni] == g
            if i.any():
                y = psi[self.kidx[self.ni[i]]] + self.n_alpha[i]
                self.x[self.igy(g)] = 0.5 * math.atan2(np.sin(2 * y).mean(), np.cos(2 * y).mean())

    # ----------------------------------------------------------------- residuals and Jacobian
    def residuals(self, x, jac=True, robust=True):
        K, cfg = self.K, self.cfg
        p = x[:3 * K].reshape(K, 3)
        v = x[3 * K:6 * K].reshape(K, 3)
        psi = x[6 * K:7 * K]
        b = x[self.ib(0):self.ib(0) + 3 * self.B].reshape(self.B, 3)
        w = x[self.iw(0):self.iw(0) + self.W]
        g = x[self.ig(0):self.ig(0) + 3 * self.G].reshape(self.G, 3)
        gy = x[self.igy(0):self.igy(0) + self.G]
        tilt = x[self.itilt]
        cy = x[self.icy]
        rbias = x[self.irb(0):self.irb(0) + self.nk]
        bz = x[self.ibz(0):self.ibz(0) + self.W]
        rr, rows, cols, vals = [], [], [], []
        blocks = []                   # (name, first row, end row): where each kind of residual sits in r (slam_run.py reads it)

        def mark(name):
            blocks.append((name, blocks[-1][2] if blocks else 0, row))
        row = 0

        def add(r, rw, cl, vl):
            rows.append(rw)
            cols.append(cl)
            vals.append(vl)

        # IMU: velocity and position in the yaw frame of the edge's start, then yaw
        e = K - 1
        i0, i1 = np.arange(e), np.arange(1, K)
        Rt = np.swapaxes(rz(psi[i0]), -1, -2)
        dRt = rz_t_dpsi(psi[i0])
        bv = b[self.bk]
        dvw = v[i1] - v[i0]
        dpw = p[i1] - p[i0] - v[i0] * self.edt[:, None]
        rv = (np.einsum("nij,nj->ni", Rt, dvw) - self.dv - bv * self.edt[:, None]) / self.sig_v[:, None]
        rp = (np.einsum("nij,nj->ni", Rt, dpw) - self.dp - 0.5 * bv * (self.edt ** 2)[:, None]) / self.sig_p[:, None]
        rpsi = (wrap(psi[i1] - psi[i0] - self.dpsi) + w[self.wk] * self.edt) / self.sig_psi
        rr += [rv.ravel(), rp.ravel(), rpsi]
        if jac:
            sv, sp_ = 1.0 / self.sig_v, 1.0 / self.sig_p
            r_base = row + 3 * np.arange(e)
            cv0, cv1, cpsi = self.iv(i0), self.iv(i1), self.ipsi(i0)
            for a in range(3):
                for c in range(3):
                    add(0, r_base + a, cv1 + c, Rt[:, a, c] * sv)
                    add(0, r_base + a, cv0 + c, -Rt[:, a, c] * sv)
                add(0, r_base + a, cpsi, np.einsum("ni,ni->n", dRt[:, a, :], dvw) * sv)
                add(0, r_base + a, self.ib(self.bk) + a, -self.edt * sv)
            r_base2 = row + 3 * e + 3 * np.arange(e)
            cp0, cp1 = self.ip(i0), self.ip(i1)
            for a in range(3):
                for c in range(3):
                    add(0, r_base2 + a, cp1 + c, Rt[:, a, c] * sp_)
                    add(0, r_base2 + a, cp0 + c, -Rt[:, a, c] * sp_)
                    add(0, r_base2 + a, cv0 + c, -Rt[:, a, c] * self.edt * sp_)
                add(0, r_base2 + a, cpsi, np.einsum("ni,ni->n", dRt[:, a, :], dpw) * sp_)
                add(0, r_base2 + a, self.ib(self.bk) + a, -0.5 * self.edt ** 2 * sp_)
            r_base3 = row + 6 * e + np.arange(e)
            add(0, r_base3, self.ipsi(i1), 1.0 / self.sig_psi)
            add(0, r_base3, self.ipsi(i0), -1.0 / self.sig_psi)
            add(0, r_base3, self.iw(self.wk), self.edt / self.sig_psi)
        row += 7 * e
        blocks.extend([("imu_velocity", 0, 3 * e), ("imu_position", 3 * e, 6 * e), ("imu_yaw", 6 * e, 7 * e)])

        # the bias walks and their priors
        rbw = (b[1:] - b[:-1]) / cfg.sig_b_rw
        rb0 = b[0] / cfg.sig_b0
        rww = (w[1:] - w[:-1]) / cfg.sig_w_rw
        rw0 = w[:1] / cfg.sig_w0
        rr += [rbw.ravel(), rb0, rww, rw0]
        if jac:
            n = self.B - 1
            rb = row + 3 * np.arange(n)
            for a in range(3):
                add(0, rb + a, self.ib(np.arange(1, self.B)) + a, np.full(n, 1.0 / cfg.sig_b_rw))
                add(0, rb + a, self.ib(np.arange(n)) + a, np.full(n, -1.0 / cfg.sig_b_rw))
            add(0, row + 3 * n + np.arange(3), self.ib(0) + np.arange(3), np.full(3, 1.0 / cfg.sig_b0))
            rw_ = row + 3 * n + 3 + np.arange(self.W - 1)
            add(0, rw_, self.iw(np.arange(1, self.W)), np.full(self.W - 1, 1.0 / cfg.sig_w_rw))
            add(0, rw_, self.iw(np.arange(self.W - 1)), np.full(self.W - 1, -1.0 / cfg.sig_w_rw))
            add(0, np.array([row + 3 * n + 3 + self.W - 1]), np.array([self.iw(0)]), np.array([1.0 / cfg.sig_w0]))
        row += 3 * (self.B - 1) + 3 + (self.W - 1) + 1
        mark("biases")

        # the gauge: north, east and yaw start at the first keyframe. The vertical is the gates'
        # heights when they have a prior (a pad's height is not known to a centimetre, and pinning
        # both makes the camera's tilt absorb the difference), else this first keyframe's height.
        sz = 0.5 if self.zprior is not None else 0.001
        rg = np.r_[p[0, :2] / 0.001, p[0, 2] / sz, psi[0] / 1e-4, v[0] / 0.01]
        rr += [rg]
        if jac:
            add(0, row + np.arange(2), self.ip(0) + np.arange(2), np.full(2, 1000.0))
            add(0, np.array([row + 2]), np.array([self.ip(0) + 2]), np.array([1.0 / sz]))
            add(0, np.array([row + 3]), np.array([self.ipsi(0)]), np.array([1e4]))
            add(0, row + 4 + np.arange(3), self.iv(0) + np.arange(3), np.full(3, 100.0))
        row += 7
        mark("gauge")

        # gates' heights
        if self.zprior is not None and len(self.zheld):
            rz_ = (g[self.zheld, 2] - self.zprior[self.zheld]) / cfg.sig_z
            rr += [rz_]
            if jac:
                add(0, row + np.arange(len(rz_)), self.ig(self.zheld) + 2, np.full(len(rz_), 1.0 / cfg.sig_z))
            row += len(rz_)
            mark("gate_heights")

        # a course map as a prior: each matched gate against its opening, the map turned and shifted onto the solve; its axis
        # against the opening's, axis against axis. Robust like the sightings, so a gate that has moved past the bound is pulled
        # with a bounded force, not one that grows with the move.
        if self.npr:
            pt, ptn, pte, ptd = x[self.ipr:self.ipr + 4]
            c_, s_ = math.cos(pt), math.sin(pt)
            P, sg, sy_ = self.pr_P, cfg.prior_sig_m, cfg.prior_sig_yaw
            q = np.c_[c_ * P[:, 0] - s_ * P[:, 1] + ptn, s_ * P[:, 0] + c_ * P[:, 1] + pte, P[:, 2] + ptd]
            dq = np.c_[-s_ * P[:, 0] - c_ * P[:, 1], c_ * P[:, 0] - s_ * P[:, 1], np.zeros(len(P))]     # dq / d(turn)
            ep = (g[self.pr_g] - q) / sg
            wp = self._huber(np.linalg.norm(ep, axis=1)) if robust else np.ones(len(ep))
            rr += [(ep * wp[:, None]).ravel()]
            if jac:
                rb = row + 3 * np.arange(len(ep))
                for a in range(3):
                    add(0, rb + a, self.ig(self.pr_g) + a, wp / sg)
                    add(0, rb + a, np.full(len(ep), self.ipr + 1 + a), -wp / sg)
                    add(0, rb + a, np.full(len(ep), self.ipr), -wp * dq[:, a] / sg)
            row += 3 * len(ep)
            ey = wrap_axis(gy[self.pr_g] - self.pr_Y - pt) / sy_
            wy = self._huber(np.abs(ey)) if robust else np.ones(len(ey))
            rr += [ey * wy]
            if jac:
                rb = row + np.arange(len(ey))
                add(0, rb, self.igy(self.pr_g), wy / sy_)
                add(0, rb, np.full(len(ey), self.ipr), -wy / sy_)
            row += len(ey)
            mark("gate_prior")

        # stacks (--rigid-stacks): the two openings of one frame share a plan position and an axis (axis against axis: 9t is flown
        # the other way from 9b); their heights stay their own
        if len(self.stk):
            sa_, sb_ = self.stk[:, 0], self.stk[:, 1]
            ns_ = len(sa_)
            rr += [((g[sb_, :2] - g[sa_, :2]) / cfg.stack_sig_m).ravel(), wrap_axis(gy[sb_] - gy[sa_]) / cfg.stack_sig_yaw]
            if jac:
                rb = row + 2 * np.arange(ns_)
                for c in range(2):
                    add(0, rb + c, self.ig(sb_) + c, np.full(ns_, 1.0 / cfg.stack_sig_m))
                    add(0, rb + c, self.ig(sa_) + c, np.full(ns_, -1.0 / cfg.stack_sig_m))
                ry = row + 2 * ns_ + np.arange(ns_)
                add(0, ry, self.igy(sb_), np.full(ns_, 1.0 / cfg.stack_sig_yaw))
                add(0, ry, self.igy(sa_), np.full(ns_, -1.0 / cfg.stack_sig_yaw))
            row += 3 * ns_
            mark("stacks")

        # the baro against the keyframe's height, less its slow offset
        rr_b = (bz[1:] - bz[:-1]) / cfg.sig_baro_rw
        rr += [rr_b, bz[:1] / cfg.sig_baro0]
        if jac:
            n = self.W - 1
            add(0, row + np.arange(n), self.ibz(np.arange(1, self.W)), np.full(n, 1.0 / cfg.sig_baro_rw))
            add(0, row + np.arange(n), self.ibz(np.arange(n)), np.full(n, -1.0 / cfg.sig_baro_rw))
            add(0, np.array([row + n]), np.array([self.ibz(0)]), np.array([1.0 / cfg.sig_baro0]))
        row += self.W
        mark("baro_offset")
        if len(self.bi):
            rba = (p[self.bi, 2] - self.bz - bz[self.bk_alt]) / cfg.sig_baro
            rr += [rba]
            if jac:
                rw_ = row + np.arange(len(rba))
                add(0, rw_, self.ip(self.bi) + 2, np.full(len(rba), 1.0 / cfg.sig_baro))
                add(0, rw_, self.ibz(self.bk_alt), np.full(len(rba), -1.0 / cfg.sig_baro))
            row += len(rba)
            mark("baro")

        # the camera's pitch error
        rr += [np.array([tilt / cfg.sig_tilt])]
        if jac:
            add(0, np.array([row]), np.array([self.itilt]), np.array([1.0 / cfg.sig_tilt]))
        row += 1
        mark("tilt_prior")

        # the camera's yaw, and the range-bias curve, each with a weak prior
        sy = cfg.sig_cam_yaw if cfg.sig_cam_yaw is not None else 1e-7
        rr += [np.array([cy / sy])]
        if jac:
            add(0, np.array([row]), np.array([self.icy]), np.array([1.0 / sy]))
        row += 1
        mark("cam_yaw_prior")
        if self.nk:
            rr += [rbias / cfg.sig_range_bias]
            if jac:
                add(0, row + np.arange(self.nk), self.irb(np.arange(self.nk)), np.full(self.nk, 1.0 / cfg.sig_range_bias))
            row += self.nk
            mark("range_bias_prior")

        # sightings: the gate in the body frame against the measurement, turned by the tilt
        Rlt = np.swapaxes(self.rl[self.kidx], -1, -2)
        Rzt = np.swapaxes(rz(psi[self.kidx]), -1, -2)
        dRzt = rz_t_dpsi(psi[self.kidx])
        dgp = g[self.label] - p[self.kidx]
        Rbw = Rlt @ Rzt
        pred = np.einsum("nij,nj->ni", Rbw, dgp)
        dz_dt = np.cross(np.array([0.0, 1.0, 0.0]), self.z)
        dz_dy = np.cross(np.array([0.0, 0.0, 1.0]), self.z)
        un = self.z / np.linalg.norm(self.z, axis=1, keepdims=True)
        res = pred - (self.z + tilt * dz_dt + cy * dz_dy)
        if self.nk:
            res = res + un * (self.rw @ rbias)[:, None]
        rs = np.einsum("nij,nj->ni", self.Q, res)
        wt_s = self._huber(np.linalg.norm(rs, axis=1)) if robust else np.ones(len(rs))
        rr += [(rs * wt_s[:, None]).ravel()]
        if jac:
            ns = len(rs)
            QR = self.Q @ Rbw * wt_s[:, None, None]
            dpsi_ = np.einsum("nij,njk,nk->ni", self.Q, Rlt, np.einsum("nij,nj->ni", dRzt, dgp)) * wt_s[:, None]
            dtilt = -np.einsum("nij,nj->ni", self.Q, dz_dt) * wt_s[:, None]
            dcy = -np.einsum("nij,nj->ni", self.Q, dz_dy) * wt_s[:, None]
            drb = np.einsum("nij,nj->ni", self.Q, un) * wt_s[:, None]
            r_b = row + 3 * np.arange(ns)
            cpk, cgk = self.ip(self.kidx), self.ig(self.label)
            for a in range(3):
                for c in range(3):
                    add(0, r_b + a, cgk + c, QR[:, a, c])
                    add(0, r_b + a, cpk + c, -QR[:, a, c])
                add(0, r_b + a, self.ipsi(self.kidx), dpsi_[:, a])
                add(0, r_b + a, np.full(ns, self.itilt), dtilt[:, a])
                add(0, r_b + a, np.full(ns, self.icy), dcy[:, a])
                for k in range(self.nk):
                    add(0, r_b + a, np.full(ns, self.irb(k)), drb[:, a] * self.rw[:, k])
        row += 3 * len(rs)
        mark("sightings")

        # normals: the gate's yaw against what the sighting's normal says, axis against axis
        rn = wrap_axis(gy[self.label[self.ni]] - psi[self.kidx[self.ni]] - self.n_alpha) / self.sig_n
        wt_n = self._huber(np.abs(rn)) if robust else np.ones(len(rn))
        rr += [rn * wt_n]
        if jac:
            r_b = row + np.arange(len(rn))
            add(0, r_b, self.igy(self.label[self.ni]), wt_n / self.sig_n)
            add(0, r_b, self.ipsi(self.kidx[self.ni]), -wt_n / self.sig_n)
        row += len(rn)
        mark("normals")

        # standing still
        if len(self.zi):
            rr += [(v[self.zi] / cfg.zupt_sig).ravel()]
            if jac:
                r_b = row + 3 * np.arange(len(self.zi))
                for a in range(3):
                    add(0, r_b + a, self.iv(self.zi) + a, np.full(len(self.zi), 1.0 / cfg.zupt_sig))
            row += 3 * len(self.zi)
            mark("zupt")

        r = np.concatenate(rr)
        # what the last call saw, for analysis (slam_run.py): the layout above, and per sighting its metric residual in the
        # body frame, the whitened one, and the robust weights (1 inside the Huber bound)
        self.blocks = blocks
        self.diag = dict(sight_res=res, sight_white=rs, sight_w=wt_s, normal_white=rn, normal_w=wt_n)
        if not jac:
            return r, None
        J = sp.csr_matrix((np.concatenate([np.atleast_1d(a).ravel() for a in vals]),
                           (np.concatenate([np.atleast_1d(a).ravel() for a in rows]),
                            np.concatenate([np.atleast_1d(a).ravel() for a in cols]))), shape=(row, self.n))
        return r, J

    def _huber(self, nr):
        k = self.cfg.huber
        return np.sqrt(np.where(nr <= k, 1.0, k / np.maximum(nr, 1e-12)))

    def solve(self, iters=40, tol=1e-4, verbose=False):
        """Levenberg-Marquardt: stops when an accepted step lowers the cost by less than `tol` of itself, when no step at any
        damping up to 1e6 lowers it at all (x is then the minimum, and is kept), or after `iters` iterations."""
        lam = 1e-4
        x = self.x.copy()
        r, J = self.residuals(x)
        cost = float(r @ r)
        for it in range(iters):
            A = (J.T @ J).tocsc()
            g = J.T @ r
            while True:
                D = sp.diags(lam * np.maximum(A.diagonal(), 1e-9), format="csc")
                try:
                    dx = spl.splu(A + D, permc_spec="COLAMD").solve(-g)
                except RuntimeError:
                    lam *= 10
                    continue
                xn = x + dx
                rn, _ = self.residuals(xn, jac=False)
                cn = float(rn @ rn)
                if cn < cost or lam > 1e6:
                    break
                lam *= 5
            if not cn < cost:
                # No damping found a step that lowers the cost: x is the minimum. Until 2026-12-06 the step was taken anyway,
                # raising the cost by a rounding error, so `rel` came out just below 0 and the test below never stopped the
                # solve: every later iteration did the same, to the `iters` cap. Flight 0185 re-detected by V3 and by the ML net
                # (2026-12-06): passes of 40 iterations that now stop at 3-5, an ML solve of about ten minutes now under two, and
                # the same map (gates within 1e-10 deg); V1pV2's sightings never reach this branch, its solve is bit-identical.
                if verbose:
                    print(f"  it {it:2d} no step lowers the cost {cost:.1f} (lam {lam:.1e}): converged")
                break
            rel = (cost - cn) / max(cost, 1e-9)
            x = xn
            r, J = self.residuals(x)
            cost = float(r @ r)
            lam = max(lam * 0.3, 1e-9)
            if verbose:
                print(f"  it {it:2d} cost {cost:12.1f} |dx| {np.linalg.norm(dx):9.3f} lam {lam:.1e}")
            if rel < tol:             # rel > 0 here: only a step that lowered the cost was taken
                break
        self.x = x
        self.cost = cost
        self.nits = it + 1
        return self

    # ---------------------------------------------------------------------------- reading it
    @property
    def gates(self):
        return self.x[self.ig(0):self.ig(0) + 3 * self.G].reshape(self.G, 3)

    @property
    def gate_yaws(self):
        return self.x[self.igy(0):self.igy(0) + self.G]

    @property
    def poses(self):
        K = self.K
        return self.x[:3 * K].reshape(K, 3), self.x[3 * K:6 * K].reshape(K, 3), self.x[6 * K:7 * K]

    @property
    def tilt(self):
        return float(self.x[self.itilt])

    @property
    def prior_tie(self):
        """--prior-map: the course map's turn (rad) and N, E, D shift onto the solve's frame, as solved; None without a prior."""
        return self.x[self.ipr:self.ipr + 4].copy() if self.npr else None

    def covariance(self):
        """The gates' marginal covariance (n, 4, 4) and the normalised cost that scales it."""
        r, J = self.residuals(self.x)
        A = (J.T @ J).tocsc()
        lu = spl.splu(A + sp.diags(np.full(self.n, 1e-9), format="csc"), permc_spec="COLAMD")
        out = np.zeros((self.G, 4, 4))
        for g in range(self.G):
            idx = [self.ig(g), self.ig(g) + 1, self.ig(g) + 2, self.igy(g)]
            rhs = np.zeros((self.n, 4))
            rhs[idx, np.arange(4)] = 1.0
            sol = lu.solve(rhs)
            out[g] = sol[idx][:, :]
        return out, float(r @ r) / max(J.shape[0] - J.shape[1], 1)


# --------------------------------------------------------------------------------- the pipeline
def keyframes(frames, cfg):
    """Frames kept at kf_dt, plus empty keyframes across any gap past max_gap."""
    kf = [frames[0]]
    for f in frames[1:]:
        if f - kf[-1] >= cfg.kf_dt:
            while f - kf[-1] > cfg.max_gap:
                kf.append(kf[-1] + cfg.max_gap * 0.8)
            kf.append(f)
    return np.array(kf)


def _interp_state(t, tf, arr):
    return np.stack([np.interp(t, tf, arr[:, c]) for c in range(arr.shape[1])], axis=1)


def support(s, label, n):
    """Per landmark: how many sightings, and over how many seconds and passes they lie."""
    secs, passes, cnt = np.zeros(n), np.zeros(n, int), np.zeros(n, int)
    for g in range(n):
        t = np.sort(s.t.values[label == g])
        cnt[g] = len(t)
        if len(t):
            secs[g] = t[-1] - t[0]
            passes[g] = 1 + int((np.diff(t) > 4.0).sum())
    return cnt, secs, passes


def reassociate(p, s, cfg):
    """Every usable sighting against every gate, by where it lands. Called with a solved Problem."""
    pos, _, psi = p.poses
    tfr = s.t.values
    roll, pitch = np.interp(tfr, p.fl.t_att, p.fl.roll), np.interp(tfr, p.fl.t_att, p.fl.pitch)
    px = _interp_state(tfr, p.t, pos)
    py = np.interp(tfr, p.t, psi)
    z = s[["zx", "zy", "zz"]].values
    q = px + np.einsum("nij,nj->ni", rz(py) @ level(roll, pitch), p.corrected(z, s.r.values))
    d = np.linalg.norm(q[:, None, :] - p.gates[None, :, :], axis=2)
    j = d.argmin(axis=1)
    best = d[np.arange(len(s)), j]
    return np.where(best < cfg.assoc_m * 0.8 + cfg.assoc_frac * s.r.values, j, -1)


def dedupe(s, label):
    """One sighting per gate per frame: the lower reprojection error wins."""
    label = label.copy()
    order = s.assign(lab=label, rp=s.reproj_px.fillna(99.0)).reset_index()
    order = order[order.lab >= 0].sort_values(["t", "lab", "rp"], kind="stable")
    drop = order.duplicated(["t", "lab"], keep="first")
    label[order["index"].values[drop.values]] = -1
    return label


def merge_landmarks(gates, label, cfg):
    """Landmarks closer than merge_m in plan and at the same height are one gate seen twice."""
    n = len(gates)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    for a in range(n):
        for b in range(a + 1, n):
            if np.linalg.norm(gates[a][:2] - gates[b][:2]) < cfg.merge_m and abs(gates[a][2] - gates[b][2]) < STACK_DZ_M:
                parent[find(b)] = find(a)
    roots = sorted({find(a) for a in range(n)})
    remap = {r: i for i, r in enumerate(roots)}
    new = np.array([remap[find(a)] for a in range(n)])
    out = np.zeros((len(roots), 3))
    for i in range(len(roots)):
        members = np.flatnonzero(new == i)
        weights = np.array([(label == m).sum() + 1 for m in members], float)
        out[i] = (gates[members] * weights[:, None]).sum(axis=0) / weights.sum()
    return out, np.where(label >= 0, new[np.clip(label, 0, n - 1)], -1)


def fold_tilt(s, tilt, offset):
    """The sightings with a further camera tilt taken into them exactly: positions turned about the camera, normals and covariances turned."""
    c, s_ = math.cos(tilt), math.sin(tilt)
    r = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])
    o = np.zeros(3) if offset is None else np.asarray(offset, float)
    out = s.copy()
    out[["zx", "zy", "zz"]] = o + (s[["zx", "zy", "zz"]].to_numpy(float) - o) @ r.T
    out[["nx", "ny", "nz"]] = s[["nx", "ny", "nz"]].to_numpy(float) @ r.T
    if "cxx" in s.columns:
        q = s[["cxx", "cxy", "cxz", "cxy", "cyy", "cyz", "cxz", "cyz", "czz"]].to_numpy(float).reshape(-1, 3, 3)
        q = r @ q @ r.T
        out[["cxx", "cxy", "cxz", "cyy", "cyz", "czz"]] = q[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    out["r"] = np.linalg.norm(out[["zx", "zy", "zz"]].to_numpy(float), axis=1)
    return out


class NothingToMap(ValueError):
    """The run has no gate in it to solve for. Said plainly at the command line."""


def run(fl, cfg, oracle=False, passes=3, verbose=False, t_window=None):
    """Front end, then `passes` of solve and re-associate. Returns the last Problem."""
    s = usable(fl, cfg)
    if t_window is not None:
        s = s[(s.t >= t_window[0]) & (s.t <= t_window[1])].reset_index(drop=True)
    imu = Imu(fl)
    # a course map as a prior (cfg.prior_map, off by default): its openings, in the map's own frame
    prior = None
    if cfg.prior_map:
        ref, _ = load_reference(cfg.prior_map)
        prior = (list(ref), np.array([ref[k][0] for k in ref]), np.array([ref[k][1] for k in ref]))
    # --prior-seed: the front end starts from the openings where the map has them, its frame taken as the start's (a course map's
    # origin is the start box, nose along north); the turn and shift between the two are solved only in the back end
    seeds = (prior[0], prior[1]) if (prior is not None and cfg.prior_seed) else None
    fe = frontend(fl, s, imu, cfg, oracle=oracle, seeds=seeds)
    label = dedupe(s, fe.label)
    gates = fe.landmarks

    # drop what was seen too briefly to be a gate
    cnt, secs, _ = support(s, label, len(gates))
    keep = np.flatnonzero((secs >= cfg.min_support_s) | (cnt >= 20))
    remap = -np.ones(len(gates), int)
    remap[keep] = np.arange(len(keep))
    gates = gates[keep]
    label = np.where(label >= 0, remap[np.clip(label, 0, None)], -1)
    if not oracle:
        gates, label = merge_landmarks(gates, label, cfg)
        label = dedupe(s, label)
    if not len(fe.t) or not len(gates):
        raise NothingToMap(f"{len(s)} usable sightings and no gate seen for long enough to be sure of it")

    trace = [dict(stage="front end", usable=len(s), landmarks=int(len(fe.landmarks)), kept=int(len(gates)),
                  labelled=int((label >= 0).sum()))]
    t_kf = keyframes(fe.t, cfg)
    p0 = _interp_state(t_kf, fe.t, fe.p)
    v0 = _interp_state(t_kf, fe.t, fe.v)
    psi0 = np.interp(t_kf, fe.t, fe.psi)
    prob = None
    calib = None
    folded = 0.0
    for k in range(passes):
        # heights free the first time, so a drifted height cannot choose the wrong stand; and, for the same reason, no course map
        # as a prior until a pass has placed the gates from the data alone (the map is matched to that pass's gates)
        first = k == 0 and passes > 1
        c = replace(cfg, sig_z=None) if first else cfg
        prob = Problem(fl, imu, c, t_kf, p0, v0, psi0, s, label, gates, prior=None if first else prior, tie_stacks=not first)
        if calib is not None:
            prob.x[prob.n - 2 - prob.nk:] = calib
        prob.solve(verbose=verbose)
        trace.append(dict(stage=f"pass {k + 1}", heights_free=c.sig_z is None, keyframes=int(prob.K), landmarks=int(prob.G),
                          sightings=int(len(prob.s)), cost=float(prob.cost), iterations=int(prob.nits), tilt_deg=math.degrees(prob.tilt),
                          tilt_folded_deg=math.degrees(folded)))
        if prior is not None:
            trace[-1].update(prior_gates=int(len(prob.pr_g)), seeded=bool(seeds is not None))
        if cfg.rigid_stacks:
            trace[-1].update(stacks_tied=int(len(prob.stk)))
        gates = prob.gates.copy()
        p0, v0, psi0 = prob.poses
        if cfg.fold_tilt and k < passes - 1:
            folded += prob.tilt
            s = fold_tilt(s, prob.tilt, fl.cam_offset)
            prob.x[prob.itilt] = 0.0
        calib = prob.x[prob.n - 2 - prob.nk:].copy()
        if k == passes - 1:
            break
        if oracle:
            continue
        label = dedupe(s, reassociate(prob, s, cfg))
        gates, label = merge_landmarks(gates, label, cfg)
        cnt, secs, _ = support(s, label, len(gates))
        keep = np.flatnonzero((secs >= cfg.min_support_s) & (cnt >= 10))
        remap = -np.ones(len(gates), int)
        remap[keep] = np.arange(len(keep))
        gates = gates[keep]
        label = np.where(label >= 0, remap[np.clip(label, 0, None)], -1)
        trace.append(dict(stage=f"re-associate {k + 1}", landmarks=int(len(gates)), labelled=int((label >= 0).sum())))
    prob.frontend = fe
    prob.prior_map = cfg.prior_map if prior is not None else None
    prob.trace = trace                 # what each stage did (slam_run.py logs it)
    prob.usable_label = label          # the final pass's label for each usable sighting (prob.usable), -1 for none
    prob.usable = s
    prob.total_tilt = folded + prob.tilt
    return prob


# ------------------------------------------------------------------------------------- the map
def axis_directions(p):
    """Each gate's through-axis as flown: a yaw is an axis with no sign until the drone crosses it.
    Returns (yaw, crossings) per gate; a gate never crossed keeps its axis's sign and reports 0."""
    pos = p.poses[0]
    yaws = p.gate_yaws.copy()
    n_cross = np.zeros(p.G, int)
    for g in range(p.G):
        n = np.array([math.cos(yaws[g]), math.sin(yaws[g]), 0.0])
        rel = pos - p.gates[g]
        d = rel @ n
        lat = np.linalg.norm(rel - d[:, None] * n, axis=1)
        i = np.flatnonzero((np.sign(d[:-1]) != np.sign(d[1:])) & (lat[:-1] < 1.5))
        if len(i):
            n_cross[g] = len(i)
            if np.sum(np.sign(d[i + 1] - d[i])) < 0:
                yaws[g] = float(wrap(yaws[g] + math.pi))
    return yaws, n_cross


def to_map(p, flight_name=""):
    """The solved course as JSON-ready data, in the frame of the first keyframe (the pad)."""
    cov, chi = p.covariance()
    yaws, crossings = axis_directions(p)
    gates = []
    for g in range(p.G):
        gates.append(dict(landmark=g, opening_centre_ned=p.gates[g].round(4).tolist(), through_axis_yaw_deg=round(math.degrees(yaws[g]), 3),
                          through_axis_ned=[round(math.cos(yaws[g]), 6), round(math.sin(yaws[g]), 6), 0.0],
                          sigma_ned_m=np.sqrt(np.diag(cov[g])[:3]).round(4).tolist(), sigma_yaw_deg=round(math.degrees(math.sqrt(cov[g, 3, 3])), 3),
                          crossings=int(crossings[g]), sightings=int((p.label == g).sum())))
    out = dict(frame="the first keyframe: the pad, nose along north", source=flight_name,
               camera_tilt_error_deg=round(math.degrees(getattr(p, "total_tilt", p.tilt)), 3),
               sigma_note="formal, from the free gauge at the pad, so they grow with distance from it", gates=gates)
    for a, b in getattr(p, "stk", np.zeros((0, 2), int)):
        # --rigid-stacks: the landmarks tied as one frame (one plan position, one axis; each its own height and way through)
        gates[a].setdefault("stack_with", []).append(int(b))
        gates[b].setdefault("stack_with", []).append(int(a))
    if p.npr:
        # --prior-map: each gate held to an opening says which, and how far it sits from where the map, turned and shifted onto
        # the solve, has that opening (the move the data won against the prior); the sigmas then include the prior's information
        tie = p.prior_tie
        c_, s_ = math.cos(tie[0]), math.sin(tie[0])
        held = dict(zip(p.pr_g.tolist(), range(len(p.pr_g))))
        for g in range(p.G):
            k = held.get(g)
            if k is None:
                gates[g].update(prior_opening=None)
                continue
            P = p.pr_P[k]
            q = np.array([c_ * P[0] - s_ * P[1] + tie[1], s_ * P[0] + c_ * P[1] + tie[2], P[2] + tie[3]])
            gates[g].update(prior_opening=p.pr_names[k], prior_offset_ned_m=(p.gates[g] - q).round(4).tolist())
        out["prior"] = dict(map=str(getattr(p, "prior_map", "")), sigma_m=p.cfg.prior_sig_m,
                            sigma_yaw_deg=round(math.degrees(p.cfg.prior_sig_yaw), 3), seeded=bool(p.cfg.prior_seed),
                            gates_held=int(len(p.pr_g)), map_turn_deg=round(math.degrees(tie[0]), 3),
                            map_shift_ned_m=np.round(tie[1:], 4).tolist(),
                            note="a prior: each held gate is pulled toward the map's opening; score against another map, or the truth")
    pos = p.poses[0]
    out["duration_s"] = round(float(p.t[-1] - p.t[0]), 1)
    out["path_length_m"] = round(float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()), 1)
    out["path_ned"] = pos[::max(1, len(pos) // 1500)].round(3).tolist()   # for the display (show_map.py), so a thinned line is enough
    if p.fl.still is not None:
        spans = [in_windows(p.t, w[None]) for w in p.fl.still]
        out["stops_ned"] = [pos[s].mean(axis=0).round(3).tolist() for s in spans if s.any()]
    if p.fl.notes:
        out["walk"] = p.fl.notes
    return out


# ---------------------------------------------------------------------------------- the scoring
def load_reference(path):
    """The openings of a course map (PQ1's survey, or a test track: tools/slam/tracks.py), keyed by the race's names: a gate's `name`
    when it has one, else its lap_gate."""
    m = json.load(open(path))
    out = {}
    for g in m["gates"]:
        k = str(g["name"]) if "name" in g else str(g["lap_gate"])
        p = np.array(g["opening_centre_ned"], float)
        if k == "9" and "name" not in g:
            k = "9t" if -p[2] > 3 else "9b"
        if k not in out:
            a = np.array(g["through_axis_ned"], float)
            out[k] = (p, math.atan2(a[1], a[0]))
    return out, m.get("_survey", {}).get("formal_sigma_cm", {})


def fit_plan(a, b, scale=False):
    """The rotation (and scale) and shift taking plan points a onto b, least squares."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    h = (a - ca).T @ (b - cb)
    th = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
    r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    sc = 1.0
    if scale:
        sc = float(np.sum(((a - ca) @ r.T) * (b - cb)) / np.sum((a - ca) ** 2))
    return r, sc, cb - sc * (r @ ca), th


def align_plan(g, R):
    """The gates g (n, 3) onto the openings R (m, 3), matched one to one, rigid in plan: from 36 starting turns 10 deg apart, a
    Hungarian match by distance, the least-squares turn and shift, the match again and the fit again. Of the fits within 2 cm + 10 %
    of the best, the one that turns least (see `score`). Returns (rms, ia, ib, rr, t, th, q): gate ia[k] is opening ib[k], q is g
    with its plan moved by (rr, t), th the turn. `score` reads a map with it; Problem ties a course map as a prior (--prior-map)."""
    from scipy.optimize import linear_sum_assignment

    def assign(gp):
        d = np.linalg.norm(gp[:, None, :] - R[None, :, :], axis=2)
        return linear_sum_assignment(d)

    fits = []
    for th0 in np.radians(np.arange(0, 360, 10)):
        c, s_ = math.cos(th0), math.sin(th0)
        gp = g.copy()
        gp[:, :2] = (np.array([[c, -s_], [s_, c]]) @ g[:, :2].T).T + (R[:, :2].mean(axis=0) - g[:, :2].mean(axis=0))
        ia, ib = assign(gp)
        rr, sc, t, th = fit_plan(g[ia, :2], R[ib, :2])
        q = g.copy()
        q[:, :2] = (rr @ g[:, :2].T).T + t
        ia, ib = assign(q)
        rr, sc, t, th = fit_plan(g[ia, :2], R[ib, :2])
        q[:, :2] = (rr @ g[:, :2].T).T + t
        e = np.linalg.norm(q[ia, :2] - R[ib, :2], axis=1)
        fits.append((float(np.sqrt((e ** 2).mean())), ia, ib, rr, t, th, q))
    least = min(f[0] for f in fits)
    near = [f for f in fits if f[0] <= least + 0.02 + 0.1 * least]
    return min(near, key=lambda f: (round(abs(float(wrap(f[5]))), 3), f[0]))


def score(p, ref_path):
    """The solved gates against the reference: matched one to one after a coarse fit, rigid in plan.

    A course that looks the same turned round (an oval, two mirrored lanes) fits as well both ways, with the gates' names swapped. Of the
    fits within 2 cm + 10 % of the best, the one that turns the map least is taken: the map's north is the nose at the start, as a course
    map's is (spawn yaw 0), so a walk or flight from the start box is not scored turned round. A course with no such symmetry has one fit
    that good, and is scored as before."""
    ref, ref_sig = load_reference(ref_path)
    names = list(ref)
    R = np.array([ref[n][0] for n in names])
    Ry = np.array([ref[n][1] for n in names])
    g, gy = p.gates, p.gate_yaws
    rms, ia, ib, rr, t, th, q = align_plan(g, R)
    rs, sc_fit, ts, _ = fit_plan(g[ia, :2], R[ib, :2], scale=True)
    qs = sc_fit * (rs @ g[ia, :2].T).T + ts
    flown, crossed = axis_directions(p)
    rows = []
    for a, b in zip(ia, ib):
        e = q[a] - R[b]
        rows.append(dict(gate=names[b], lm=int(a), e_n=e[0], e_e=e[1], e_d=e[2], e_plan=float(np.hypot(e[0], e[1])),
                         e_yaw_deg=math.degrees(float(wrap_axis(gy[a] + th - Ry[b]))),
                         axis_ok=bool(abs(float(wrap(flown[a] + th - Ry[b]))) < math.pi / 2) if crossed[a] else None,
                         n_sight=int((p.label == a).sum())))
    t_ = pd.DataFrame(rows)
    return dict(table=t_, rms_plan=rms, scale=sc_fit, rms_plan_scaled=float(np.sqrt((np.linalg.norm(qs - R[ib, :2], axis=1) ** 2).mean())),
                rot_deg=math.degrees(th), n_lm=len(g), n_ref=len(names), unmatched=sorted(set(range(len(g))) - set(ia.tolist())),
                rms_yaw_deg=float(np.sqrt((t_.e_yaw_deg ** 2).mean())), ref_sig=ref_sig, order=names)


def print_walk(fl):
    """What the walk's data is, before any solve: the calibration it comes through and whether the board agrees with it."""
    n = fl.notes
    c = n["camera"]
    print(f"camera: {c['source']}  sha256 {c['sha256'][:12]}" + ("" if c["sha256"] == c["logged_sha256"] else f"  (NOT the file the drone ran on, {c['logged_sha256'][:12]})"))
    print(f"        fx {c['fx']:.1f} fy {c['fy']:.1f} cx {c['cx']:.1f} cy {c['cy']:.1f} at {c['image_width']} px, corners in {c['tap_width']} px, file tilt {c['tilt_file_deg']:+.2f} deg, detector {c['detector']}")
    print(f"sightings: {n['sightings_logged']} logged, {n['sightings_with_corners']} with corners, {n['sightings_used']} used")
    a = n["agreement"]
    print(f"re-solved against the board's own fixes: range {a['range_frac'] * 100:+.2f} %, normal {a['normal_deg']:.2f} deg (medians over {a['n']})")
    if c["sha256"] == c["logged_sha256"] and a["n"] and (abs(a["range_frac"]) > 0.01 or a["normal_deg"] > 3.0):
        print("WARNING: the same calibration should agree with the board to well under 1 %: check the tap width and the corner slots")
    print(f"standing still: {n['still_windows']} windows, {n['still_s']:.0f} s")
    print(f"roll/pitch from {n['attitude']}; the FC minus the raw IMU's: roll {n['fc_minus_imu_deg']['roll_rms']:.2f} deg rms, pitch {n['fc_minus_imu_deg']['pitch_rms']:.2f} deg rms")


def parse_heights(text):
    """--gate-heights: '1.394,4.093' -> (1.394, 4.093), m above the floor."""
    try:
        h = tuple(float(x) for x in str(text).split(",") if x.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: heights in metres, comma-separated, such as 1.394,4.093") from None
    if not h or any(not math.isfinite(x) or x <= 0.0 for x in h):
        raise argparse.ArgumentTypeError(f"{text!r}: each height a positive number of metres above the floor")
    return h


def add_prior_args(ap):
    """--prior-map and its options, the same in gate_slam.py and slam_run.py (apply_prior_args sets them on a Cfg)."""
    ap.add_argument("--prior-map", default=None, metavar="MAP",
                    help="a course map (course_map_pq1.json, or any) as a PRIOR on the gates: from the second pass, each gate within "
                         "1.5 m of an opening (after the map is fitted onto the solve) is held to it, the map turned and shifted by "
                         "unknowns solved with the rest, so only the course's shape is held. Off by default: the course mapped may have "
                         "moved, and a map scored against the map it was given measures nothing")
    ap.add_argument("--prior-seed", action="store_true",
                    help="--prior-map: also start the front end from the map's openings (association and the count)")
    ap.add_argument("--prior-sigma", type=float, default=0.5, metavar="M",
                    help="--prior-map: each held gate's sigma against its opening, m, each axis (default 0.5, about the largest move "
                         "expected of a rebuilt course); 0: no prior on the positions or axes, the seed alone")
    ap.add_argument("--prior-yaw-sigma", type=float, default=5.0, metavar="DEG",
                    help="--prior-map: each held gate's axis against its opening's, deg (default 5)")
    ap.add_argument("--free-stacks", action="store_true",
                    help="solve a stack's openings apart. By default a stack (two landmarks within 1.2 m in plan and at least 1.3 m "
                         "apart in height, as PQ1's 9t over 9b) is one frame: from the second pass its openings share one plan "
                         "position and one axis, each keeping its height and its way through")


def apply_prior_args(cfg, a):
    """add_prior_args' options onto cfg. A namespace without them (trace_solve.py builds its own for slam_run.load) is no prior,
    and the Cfg's own rigid_stacks (on)."""
    if getattr(a, "free_stacks", False):
        cfg.rigid_stacks = False
    prior_map, prior_seed = getattr(a, "prior_map", None), bool(getattr(a, "prior_seed", False))
    if prior_map:
        if a.prior_sigma < 0 or a.prior_yaw_sigma <= 0:
            raise SystemExit("--prior-sigma must be >= 0 and --prior-yaw-sigma > 0")
        cfg.prior_map = prior_map
        cfg.prior_seed = prior_seed
        cfg.prior_sig_m = a.prior_sigma if a.prior_sigma > 0 else None
        cfg.prior_sig_yaw = math.radians(a.prior_yaw_sigma)
    elif prior_seed:
        raise SystemExit("--prior-seed needs --prior-map")
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", default="regression/baseline/gollum_0185", help="a regression/baseline/ case")
    ap.add_argument("--run-csv", default=None, help="a run's csv/ directory instead (export_aigplog.py, bag_to_csv.py)")
    ap.add_argument("--walk", default=None, metavar="RUN_DIR", help="a hand-carried walk's run directory")
    ap.add_argument("--camera", default=None, metavar="JSON",
                    help="--walk: solve the logged pixels through this camera_intrinsics.json instead of the one the drone ran on")
    ap.add_argument("--fc-attitude", action="store_true", help="--walk: roll and pitch from the FC instead of the raw IMU")
    ap.add_argument("--out", default=None, help="write the solved map here, as JSON")
    ap.add_argument("--score-out", default=None, metavar="JSON",
                    help="write the numbers of the last line here (plan rms, scale, yaw rms, tilt, landmarks): what a scenario "
                         "yaml judges (tools/scenario.py). With --reference none: the landmark count and the tilt only")
    ap.add_argument("--reference", default="flight_client/course_map_pq1.json", help="scoring only; 'none' skips it")
    ap.add_argument("--oracle", action="store_true", help="take the logged gate labels (decided against the reference)")
    ap.add_argument("--gate-heights", default=None, metavar="H[,H...]", type=parse_heights,
                    help="the course's gate stand heights, m above the floor, when known (PQ1's: 1.394,4.093). A gate solved within "
                         "0.6 m of one is then held to it, and the map's heights are above the floor. Default: none, every height "
                         "from the data, above the start")
    add_prior_args(ap)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    cfg = walk_cfg() if a.walk else Cfg()
    if a.gate_heights:
        cfg.gate_heights = a.gate_heights
    apply_prior_args(cfg, a)
    if a.prior_map and a.reference != "none" and Path(a.prior_map).resolve() == Path(a.reference).resolve():
        print(f"WARNING: --prior-map and --reference are the same map ({a.prior_map}): the score below is against the prior itself")
    if a.walk:
        fl = load_walk(a.walk, camera=a.camera, fc_attitude=a.fc_attitude)
        print_walk(fl)
    else:
        fl = load_run_csv(a.run_csv) if a.run_csv else load_replay_baseline(a.baseline)
    try:
        p = run(fl, cfg, oracle=a.oracle, verbose=a.verbose)
    except NothingToMap as e:
        sys.exit(f"nothing to map: {e}")
    if a.out:
        Path(a.out).write_text(json.dumps(to_map(p, a.walk or a.run_csv or a.baseline), indent=1))
    pd.set_option("display.width", 200)
    tilt_deg = math.degrees(getattr(p, "total_tilt", p.tilt))
    if a.reference == "none":
        g = pd.DataFrame(to_map(p)["gates"])
        print(g[["landmark", "opening_centre_ned", "through_axis_yaw_deg", "sigma_ned_m", "sigma_yaw_deg", "crossings", "sightings"]].to_string(index=False))
        print(f"{p.G} landmarks; camera tilt {tilt_deg:+.2f} deg against the file")
        if a.score_out:
            Path(a.score_out).write_text(json.dumps(dict(landmarks=int(p.G), tilt_deg=tilt_deg), indent=1))
        return
    sc = score(p, a.reference)
    print(sc["table"].round(3).to_string(index=False))
    print(f"plan rms {sc['rms_plan']:.3f} m rigid, {sc['rms_plan_scaled']:.3f} m with scale {sc['scale']:.4f}; "
          f"yaw rms {sc['rms_yaw_deg']:.2f} deg; tilt {tilt_deg:+.2f} deg; landmarks {sc['n_lm']}/{sc['n_ref']}")
    if a.score_out:
        Path(a.score_out).write_text(json.dumps(dict(
            plan_rms_m=float(sc["rms_plan"]), plan_rms_scaled_m=float(sc["rms_plan_scaled"]), scale=float(sc["scale"]),
            yaw_rms_deg=float(sc["rms_yaw_deg"]), tilt_deg=tilt_deg, landmarks=int(sc["n_lm"]), reference_gates=int(sc["n_ref"]),
            unmatched=[int(x) for x in sc["unmatched"]], reference=a.reference), indent=1))


if __name__ == "__main__":
    main()
