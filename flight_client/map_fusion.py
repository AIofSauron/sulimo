"""Gate sightings into the ESKF against the PQ1 map: identity, noise, fusion,
recovery. One module for the offline replay (tools/replay/replay_vision.py) and
the board (onboard/start_sequence.py --gate-map); numpy only, no I/O, no clock.

Per frame, `MapFusion.offer(sightings, eskf, t_now)`, under the estimator's lock:

  1. SCORE     each sighting against the 11 openings: the position innovation's
               NIS on the filter's own S = H P H^T + V (METHOD 5.3), plus the
               gate-plane normal against the map's through-axis, sign-free, as a
               fourth degree of freedom. A BEARING-ONLY sighting (no corner fit,
               range_trusted False) is measured as the candidate gate's predicted
               vector projected onto the ray, so the innovation is transverse
               only; a gate predicted behind or beside the ray is not a candidate.
  2. JOINT     when two or more sightings have candidates, the assignment that
               fits jointly (eskf15.joint_landmark_nis: the pose cross-terms make
               a coherent offset cheap and a relative mismatch dear) wins; a
               sighting whose gate differs between the best assignment and the
               runner-up is ambiguous and skipped. One gate per sighting, one
               sighting per gate.
  3. FUSE      every matched sighting, sequentially, inside one rewind_scope at
               the frame's capture time: update_landmark_body with attitude
               coupling, then update_normal_body. Consecutive fixes on the same
               gate are correlated (map offset, attitude; lag-1 0.8-0.98 on run
               0019), so the k-th accepted fix on a gate within `tau_c` is fused
               with k x V -- a burst then carries sum 1/k, about one independent
               fix per tau_c, instead of thirty. A bearing-only sighting matched to
               a gate within `near_field_m` of the estimate is not fused: flying
               through that gate, what the camera sees of it is not its centre.
  4. LOST      once the horizontal position sigma passes `lost_sigma_m` (half the
               closest gate spacing) the nearest opening is no longer evidence of
               identity: nothing is matched, and the sightings feed a hypothesis
               list (`Reloc`) instead. Each ranged sighting with a normal implies
               a pose under every gate x side (yaw from the normal against the
               axis); the filter's heading, good through a gap, discards the
               sides and orientations that disagree; hypotheses are carried
               across frames by the filter's own odometry and pruned by the next
               sightings. A unique survivor snaps the pose back (attitude
               untouched).
     LOST EXIT (`lost_exit_frames` > 0; off in the class, on for flight from
               2026-11-22): without a snap the state above is a latch -- nothing
               fuses, so the sigma only grows. A lost filter whose covariance is
               still honest (a long blind spell after tracking, not a walkabout)
               leaves it on sightings that are UNAMBIGUOUS under that covariance:
               the frame's ranged rows with a normal, assigned to openings jointly
               (joint_landmark_nis; heading term widened by the filter's own yaw
               variance), the best assignment inside the joint gate and every other
               at least `lost_exit_margin` NIS worse, on `lost_exit_frames` frames
               that imply the same pose. That frame's rows then go through the
               normal path below -- the same scoring, gates and Kalman update, no
               reset, no bypass -- and every other row of the frame (bearings,
               partials) waits. An ambiguous frame abstains. See _lost_exit.
"""
import collections
import copy
import itertools
import json
import math
import os

import numpy as np

from aux_heads import GATE_DEPTH_HALF_M      # half the frame's depth: the gate's mid-plane is this far behind its printed face

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_PATH = os.path.join(HERE, "course_map_pq1.json")
# The maps a flight can fly (--gate-map-file; a name here or a path). "survey": the 2026-09-21 hand survey (the file every flight
# to date flew; which plane its centres are on is not resolvable, step3/report_map.md). "cam": the camera bundle-adjusted map
# fitted WITHOUT 0185 (gsc-map 20023a4 map_ba.py fit P_non0185, written by tools/amodal_corners/gsc/board/map/write_map.py
# --plane mid --flight): every opening's MID-PLANE centre and level through-axis, 9t rigid on 9b.
MAP_FILES = {"survey": "course_map_pq1.json", "cam": "course_map_pq1_cam.json"}
# The map's own error, measured WITHOUT 0185 and without gate 9 (gsc-runvar tools/amodal_corners/gsc/runvar/map_sigma_prov.py on
# gsc-map 20023a4's corrections_P_non0185.json; report_map.md section 4.5's sqrt(fit sigma^2 + movement sigma^2)): fit = the pooled
# P_non0185 fit's run spread / sqrt(n runs), movement = the rms of the four non-0185 session fits about it; per gate, then pooled
# (mean variance) over gates 1-8, 10. A world-frame (h, h, v) standard deviation. (0.04, 0.02) before 2026-10-29 was a rounded
# reading of the well-seen gates only. --gate-map-sigma-hv / --gate-map-main-sigma-hv.
MAP_SIGMA_HV_MEASURED = (0.060, 0.027)
# THE FIXED MODEL'S FLOORS, MEASURED (gsc-fbgate 2026-11-03, --gate-map-floors measured; step3/progress.md "FLOORS DESIGN",
# tables/fbgate/floors.json, tools/amodal_corners/gsc/fbgate/fbrng.py): Noise (r_floor, t_floor) m. The defaults 0.30 / 0.20 were
# sized for the 2026-09 classical detectors; the current main net's ranged fixes within 10 m are good to 1.3 cm along the ray and
# 0.6 cm across it (median), 4.1 / 1.1 cm p90, against the detector-free references of 21 non-0185 real logs (12228 rows, both
# drones alike, leave-one-log-out 4.0-4.2 / 1.1-1.2 cm). The floors are those p90s. At 0.30 / 0.20 every near fix is fused as
# 20-40x worse than it is, the pose stays soft, and far fixes (the far opening's geometry through yaw and position) pull it: on 0200
# that cost 1 cm of every near gate's estimate. Only the floors change: the detector's range sigma, k_r, k_t (2 % of range), the
# map term and every other part of the fixed model are as they were.
FLOORS_MEASURED = (0.041, 0.011)
# --gate-map-floors method (gsc-fbgate 2026-11-03, step3/progress.md "F2 PRE-REGISTRATION", tables/fbgate/floors_method.json): the
# floors per detector method, each its own p90 per axis on the same rows. One pooled floor is the outer/inner rows' (9300 + 2359
# rows) and fuses the rare bad methods (mixed, amodal: 15-28 cm along) 7-25x harder than the defaults (0194 gate 3 at 1.6-3.3 m).
# A method not listed (fewer than 50 measured rows, or none) keeps the defaults.
FLOORS_BY_METHOD = {"v2+net+pnp+trusted+outer": (0.036, 0.010), "v2+net+pnp+trusted+inner": (0.040, 0.012),
                    "v2+net+pnp+trusted+mixed": (0.152, 0.038), "v2+amodal+pnp+own": (0.276, 0.159),
                    "v2+amodal+pnp+head": (0.128, 0.123)}
# THE CASCADE'S V3 FLOORS (gsc-cascade 2026-11-06, --gate-map-v3-floors measured; step3/progress.md [cascade]): the detector cascade
# (tools/amodal_corners/gsc/cascade/cascade_arms.py) adds the V3 classical detector's ranged rows, method "v3/<V3 method>", for the
# gates the main net does not range. They are not the main net's fixes, so they do not get its floors: their own p90 |error| per axis
# (along-ray, transverse), ranged V3 rows within 10 m against the detector-free references, by FLOORS_MEASURED's rule and tool
# (fbrng.py), on the 18 dev logs of that measurement that are neither judge logs (0200 / 0135 / 0127) nor 0185: per V3 method with
# >= 50 matched rows (as FLOORS_BY_METHOD), the pooled V3 p90 for any other (11589 rows; pooled LOO along 2.95-3.13, across 1.02-1.07
# cm; frodo / gollum alike). hsv+solvepnp is V3's one loose method (27.6 / 10.3 cm). Nothing fitted to a fusion score.
V3_PREFIX = "v3/"
FLOORS_V3 = {V3_PREFIX: (0.0306, 0.0105),
             V3_PREFIX + "hsv+edges+solvepnp": (0.0287, 0.0105), V3_PREFIX + "hsv+inner-solvepnp": (0.0116, 0.0033),
             V3_PREFIX + "hsv+partial": (0.0381, 0.0080), V3_PREFIX + "hsv+solvepnp": (0.2760, 0.1028),
             V3_PREFIX + "v2+pnp+trusted+inner": (0.0197, 0.0069), V3_PREFIX + "v2+pnp+trusted+mixed": (0.0160, 0.0072),
             V3_PREFIX + "v2+pnp+trusted+outer": (0.0220, 0.0083)}
# Where the map's error goes in a partial row with the bias states (MapFusion partial_corr_map, --gate-map-partial-corr-map).
PARTIAL_CORR_MAPS = ("iso", "white", "bias")
# MAP STATES (gsc-fbgate 2026-11-03; MapFusion map_states, --gate-map-states): the ColoredBias tau the filter is enabled with when
# only the map states use it (their slots are random constants: tau is never read for them).
MAP_STATE_TAU = 1.0


def map_path(name):
    """A --gate-map-file value as a path: a MAP_FILES name, else a path (relative to this directory when not absolute)."""
    name = str(name)
    if name in MAP_FILES:
        return os.path.join(HERE, MAP_FILES[name])
    return name if os.path.isabs(name) else os.path.join(HERE, name)

# chi-square quantiles, dof 1..16 (scipy.stats.chi2.ppf, precomputed: no scipy on the hot path)
CHI2 = {
    0.95: {1: 3.841, 2: 5.991, 3: 7.815, 4: 9.488, 5: 11.070, 6: 12.592, 7: 14.067, 8: 15.507, 9: 16.919,
           10: 18.307, 11: 19.675, 12: 21.026, 13: 22.362, 14: 23.685, 15: 24.996, 16: 26.296},
    0.99: {1: 6.635, 2: 9.210, 3: 11.345, 4: 13.277, 5: 15.086, 6: 16.812, 7: 18.475, 8: 20.090, 9: 21.666,
           10: 23.209, 11: 24.725, 12: 26.217, 13: 27.688, 14: 29.141, 15: 30.578, 16: 32.000},
    0.999: {1: 10.828, 2: 13.816, 3: 16.266, 4: 18.467, 5: 20.515, 6: 22.458, 7: 24.322, 8: 26.124, 9: 27.877,
            10: 29.588, 11: 31.264, 12: 32.909, 13: 34.528, 14: 36.123, 15: 37.697, 16: 39.252},
}


def chi2(conf, dof):
    return CHI2[conf][min(int(dof), 16)]


def load_map(path=MAP_PATH):
    """The 11 physical openings: lap 0 of the unrolled map, as dicts
    (gate_id, label, p NED, axis unit NED). `path` a file, or a MAP_FILES name ("survey", "cam")."""
    m = json.load(open(map_path(path)))
    gates = []
    for g in m["gates"]:
        if g["lap"] != 0:
            continue
        ax = np.asarray(g["through_axis_ned"], float)
        gates.append(dict(gate_id=int(g["gate_id"]), label=str(g["lap_gate"]),
                          p=np.asarray(g["opening_centre_ned"], float), axis=ax / np.linalg.norm(ax)))
    return gates


def rot_level(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return ry @ rx


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def implied_pose(pos_body, normal_body, gate, side, roll, pitch, yaw_filter=None):
    """(p, yaw) of the drone if this sighting is `gate` seen from `side` (+1: the
    PnP normal, which points at the camera, is -axis in the world -- the side the
    course approaches from; -1: the other). Roll and pitch are the filter's.

    The returned yaw is always the one the gate normal implies: that is what the
    caller tests the side against. `yaw_filter` changes only which yaw BUILDS THE
    POSITION -- "de-rotation", the filter's attitude with the PnP's relative
    translation (References/2601.15222v1.pdf, MonoRace, Fig. 7b).

    **Measured on run 0045 (2026-09-17) and it is WORSE here: leave it off.**
    Lost 54 -> 107 s, frames with a fix 41 -> 22 %, terminal sigma 36 m -> 1.2 km.
    The reasoning it was built on -- a noisy normal is a lever arm on the implied
    position, 10 deg at 15 m throwing it 2.6 m past the 1.5 m tol_m -- is true and
    still the wrong trade *in recovery*. Each (gate, side) hypothesis is otherwise
    SELF-CONSISTENT: the yaw that makes that gate's normal fit, and the position
    that same yaw implies. Carrying it across frames then tests whether that pose
    persists. Share one yaw across every hypothesis and an error d in it moves
    them all by r*tan(d) the same way -- a common mode the cross-frame test cannot
    see, so they agree with each other while all being wrong, and the two-gate
    snap fires confidently on a wrong pair (2 relocalisations instead of 3, and a
    far worse end). The premise "a lost filter's attitude is still good" is also
    unsupported: the drift that ruined the position ran through the landmark
    update's attitude coupling too.

    The general lesson, worth not relearning: recovery must not substitute the
    filter's own state for the measurement, because recovery is for exactly when
    that state is wrong. The gate normal is the only independent information a
    lost filter has. De-rotation belongs on the MAIN fusion path, where the filter
    is tracking and its attitude really is better than one distant normal
    (TODO §6)."""
    n = normal_body / max(np.linalg.norm(normal_body), 1e-9)
    n_lvl = rot_level(roll, pitch) @ n
    ax = -side * gate["axis"]
    yaw = wrap(math.atan2(ax[1], ax[0]) - math.atan2(n_lvl[1], n_lvl[0]))
    R = rot_z(yaw if yaw_filter is None else float(yaw_filter)) @ rot_level(roll, pitch)
    return gate["p"] - R @ pos_body, yaw


# ============================================================ camera pitch ==
PAD_MAX_RANGE_M = 12.0       # the start gate is 8 m from the box, 2.5 m from the pad in the box
PAD_MAX_REPROJ_PX = 1.0      # a clean classical fit: 0.68 px mean from the pad (Gollum 0077)
PAD_MAX_REPROJ_PX_V2 = 2.0   # v2's corners are line intersections, the classical's are
                             # edge-refined: the same gate-1 fit from the pad reads 1.46 px RMS
                             # median (p90 2.05) against the classical's 0.68 mean (0077,
                             # 2026-09-19), so the classical's bar passed 1 % of v2's pad frames;
                             # 2.0 passes 87 %


def pad_reproj_bar(method, max_reproj_px=PAD_MAX_REPROJ_PX):
    """The pad rule's reprojection bar for a sighting produced by `method`: the classical's,
    or v2's own (PAD_MAX_REPROJ_PX_V2) for a `v2...` sighting. One rule for the map path
    (pad_candidate here) and the single gate (gate_hold.pad_candidate)."""
    if str(method or "").startswith("v2"):
        return max(float(max_reproj_px), PAD_MAX_REPROJ_PX_V2)
    return float(max_reproj_px)


def pad_candidate(sightings, max_range_m=PAD_MAX_RANGE_M, max_reproj_px=PAD_MAX_REPROJ_PX):
    """The frame's largest clean ranged sighting with a normal: the start gate, seen from
    the pad (MapFusion.init_from_gate and pad_pitch pick it the same way; gate_hold.pad_candidate
    is the single gate's form of the same rule). None if none."""
    best = None
    for s in sightings:
        bar = pad_reproj_bar(getattr(s, "method", ""), max_reproj_px)
        if (s.range_trusted and s.normal_body is not None and s.range_m <= max_range_m
                and (s.reproj_px is None or not np.isfinite(s.reproj_px) or s.reproj_px <= bar)
                and (best is None or s.area_px > best.area_px)):
            best = s
    return best


def retilt_sighting(s, d, cam_offset):
    """The sighting as it would have been published with the camera tilted `d` rad further
    up: the rotation about body y is about the CAMERA (the lever arm comes off the position
    and goes back on), a normal just rotates. The same form as replay_vision.retilt."""
    c, sn = math.cos(d), math.sin(d)
    Ry = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])
    off = np.asarray(cam_offset, float)
    s.pos_body = off + Ry @ (s.pos_body - off)
    if s.pos_cov_body is not None:                       # the measured covariance turns with the body-frame vector it belongs to
        s.pos_cov_body = Ry @ s.pos_cov_body @ Ry.T
    if s.normal_body is not None:
        s.normal_body = Ry @ s.normal_body
    if getattr(s, "partial", None) is not None:           # the partial's body-frame basis turns with it (R is in its own k-space)
        s.partial = Partial(Ry @ s.partial.U, s.partial.R, s.partial.alias, s.partial.member)
    return s


def pad_pitch(s, h_gate, h_cam, cam_offset, roll, pitch, span=math.radians(15.0)):
    """The tilt correction (rad, up-positive, added to camera_tilt_deg) that puts sighting
    `s` of an opening `h_gate` m up at the elevation it must have from a lens `h_cam` m up,
    the body at `roll`, `pitch` (METHOD 5.4). Bisection over +-span; None if no root."""
    u0 = np.asarray(s.pos_body, float) - np.asarray(cam_offset, float)
    L = rot_level(roll, pitch)

    def f(d):
        c, sn = math.cos(d), math.sin(d)
        w = L @ np.array([c * u0[0] + sn * u0[2], u0[1], -sn * u0[0] + c * u0[2]])
        horiz = math.hypot(w[0], w[1])
        return math.atan2(-w[2], horiz) - math.atan2(h_gate - h_cam, horiz)

    lo, hi = -span, span
    f_lo = f(lo)
    if f_lo * f(hi) > 0:
        return None
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if f_lo * f_mid <= 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


# ============================================================ sightings ==
class Sighting:
    """One detection in the body frame at capture time `t_cap` (s, the
    estimator's clock). `range_trusted` False is bearing-only: the direction is
    the measurement, `pos_body`'s length is not. `range_sigma_m`, when the
    detector gives one, replaces the fraction-of-range model."""

    __slots__ = ("t_cap", "frame", "det", "pos_body", "normal_body", "range_trusted", "range_sigma_m",
                 "reproj_px", "area_px", "method", "opening_center", "pos_cov_body", "normal_sigma", "partial", "point")

    def __init__(self, t_cap, pos_body, normal_body=None, range_trusted=True, range_sigma_m=None,
                 reproj_px=float("nan"), area_px=0.0, method="", opening_center=False, frame=-1, det=0,
                 pos_cov_body=None, normal_sigma=None, partial=None, point=None):
        self.t_cap, self.frame, self.det = float(t_cap), int(frame), int(det)
        self.pos_body = np.asarray(pos_body, float)
        self.normal_body = None if normal_body is None else np.asarray(normal_body, float)
        self.range_trusted = bool(range_trusted)
        self.range_sigma_m = None if range_sigma_m is None or not np.isfinite(range_sigma_m) else float(range_sigma_m)
        self.reproj_px, self.area_px = float(reproj_px), float(area_px)
        self.method, self.opening_center = str(method), bool(opening_center)
        # the fix's MEASURED covariance (pose_uncertainty.py): the gate centre's 3 x 3 in the body frame and the normal's
        # 1-sigma tilt (rad). None = none was measured; Noise.V then keeps its fixed model. Read only when Noise.pose_cov.
        self.pos_cov_body = None if pos_cov_body is None else np.asarray(pos_cov_body, float).reshape(3, 3)
        self.normal_sigma = None if normal_sigma is None or not np.isfinite(normal_sigma) else float(normal_sigma)
        # a RANK-k PARTIAL measurement (read only by MapFusion(partial=True); None everywhere else): a Partial, the
        # subspace the fallback's solver observed (body frame) and its k x k covariance; pos_body is the centre it projects
        self.partial = partial
        # the point pos_body measures: "face" (the camera-facing face centre: the 8-corner PnPs) or "mid" (the gate's mid-plane
        # centre); None: from the method (point_of / solves_mid_plane). to_mid_plane sets it "mid" when it moves the fix.
        self.point = point_of(self) if point is None else str(point)
        if self.point not in ("face", "mid"):
            raise ValueError("Sighting.point %r: 'face' or 'mid'" % (point,))

    @property
    def range_m(self):
        return float(np.linalg.norm(self.pos_body))

    @classmethod
    def from_observation(cls, o, t_cap, frame=-1, det=0, unc=None):
        """From a gate_detector.GateObservation (the board). `unc`: a pose_uncertainty.PoseUncertainty, or None (the
        default: no covariance is measured and the sighting is the one it always was)."""
        cov = None if unc is None else unc.for_observation(o)
        # "external": a pose estimated jointly elsewhere (the gate-9 stack stage) with its own covariance, as C++ carries it
        ok = cov is not None and cov.reason in ("ok", "external") and bool(np.all(np.isfinite(cov.pos_cov_body)))
        return cls(t_cap, o.pos_body_xyz, o.normal_body_xyz, range_trusted=bool(o.range_trusted),
                   range_sigma_m=o.range_sigma_m, reproj_px=(float("nan") if o.reproj_error_px is None else o.reproj_error_px),
                   area_px=float(o.area_px or 0.0), method=o.method, opening_center=bool(o.opening_center),
                   frame=frame, det=det, pos_cov_body=cov.pos_cov_body if ok else None,
                   normal_sigma=cov.normal_sigma if ok else None)

    @classmethod
    def from_row(cls, r):
        """From a pnp_obs.csv row (the replay's stored sweep)."""
        nx = getattr(r, "nx", float("nan"))
        normal = None if nx is None or not np.isfinite(nx) else np.array([r.nx, r.ny, r.nz], float)
        rs = getattr(r, "range_sigma_m", None)
        rp = r.reproj_px
        cxx = getattr(r, "cov_xx", None)                       # the stored sweep's measured covariance (COV_COLUMNS), if any
        cov = None
        if cxx is not None and np.isfinite(cxx):
            cov = np.array([[r.cov_xx, r.cov_xy, r.cov_xz], [r.cov_xy, r.cov_yy, r.cov_yz], [r.cov_xz, r.cov_yz, r.cov_zz]], float)
        return cls(r.t_cap, [r.px, r.py, r.pz], normal, range_trusted=bool(r.range_trusted),
                   range_sigma_m=None if rs is None or (isinstance(rs, float) and not np.isfinite(rs)) else rs,
                   reproj_px=float("nan") if rp is None else rp, area_px=r.area_px, method=r.method,
                   opening_center=bool(getattr(r, "opening_center", "inner" in str(r.method) or "nf-" in str(r.method))),
                   frame=r.frame, det=r.det, pos_cov_body=cov, normal_sigma=getattr(r, "cov_normal_sigma", None))

    def __repr__(self):
        return (f"<Sighting t={self.t_cap:.3f} {self.method} r={self.range_m:.1f}"
                f"{'' if self.range_trusted else ' bearing-only'} reproj={self.reproj_px:.2f}>")


class Partial:
    """What a rank-k partial sighting measured: U (3 x k, orthonormal columns, BODY frame) and R (k x k, m^2) -- the
    measurement is U^T pos_body -- and `alias`: True when the publisher could not tell the two members of a stack apart
    (the 9t/9b 2.70 m alias), so U spans only directions both members agree on and the sighting is matched to the stack,
    never to one member (aligned-fallback design 2.2 and 3.4 M1; eskf15.update_landmark_body_partial).
    `member`: the stack member (map label, e.g. "9t") the publisher resolved FROM THE IMAGE (GSC how "solver:*"); the
    association then takes that member and never folds the sighting into the stack mixture, so the member identity does
    not depend on the filter's own (possibly drifted) state along the stack axis. None: the filter's NIS decides."""

    __slots__ = ("U", "R", "alias", "member")

    def __init__(self, U, R, alias=False, member=None):
        U = np.asarray(U, float).reshape(3, -1)
        k = U.shape[1]
        if not 1 <= k <= 3:
            raise ValueError("Partial: k = %d, want 1..3" % k)
        self.U, self.R, self.alias = U, np.asarray(R, float).reshape(k, k), bool(alias)
        self.member = None if member is None or self.alias else str(member)

    @property
    def k(self):
        return int(self.U.shape[1])

    def __repr__(self):
        return "<Partial k=%d%s>" % (self.k, " alias" if self.alias else "")


def stacks_of(gates, tol_m=0.1):
    """The map's stacks: pairs (i, j) of openings at one north/east within tol_m, at different heights (9t over 9b)."""
    out = []
    for i in range(len(gates)):
        for j in range(i + 1, len(gates)):
            d = np.asarray(gates[i]["p"], float) - np.asarray(gates[j]["p"], float)
            if math.hypot(d[0], d[1]) <= tol_m and abs(d[2]) > 1.0:
                out.append((i, j))
    return out


# the stored sweep's columns for a measured covariance (tools/replay/v1pv2_frames.py --pose-cov writes them, from_row reads them)
COV_COLUMNS = ("cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz", "cov_zz", "cov_normal_sigma")


def pnp_length(s):
    """True when a sighting's length is a PnP fit's range, whatever range_trusted says: the classical
    `*solvepnp` methods and v2's `v2+pnp*` (a far-bound or normal-rule demotion keeps the fit's
    pos_body). Bbox, centroid, chamfer, near-field and v2 corner-only bearings carry no such range.
    The C++ twin is map_fusion.cpp pnp_length."""
    m = s.method
    return "solvepnp" in m or "+pnp" in m


# ============================================================ the point a fix measures ==
# ONE POINT CONVENTION (gsc-integrate, step3/report_time.md section 5 and report_map.md section 2). A gate is a 0.10 m deep frame.
# The fixes that solve their pose with the frame's DEPTH in the model give its MID-PLANE centre: the amodal fallback's own 8-corner
# PnP (aux_heads.solve_pose: the corners of the face toward the camera at z = -+GATE_DEPTH_HALF_M), the pose head (pv6: its target
# is the mid-plane), GSC (gsc_geom: mid-plane z = 0) -- and every real label. Every other fix -- the main net's / v2's / the
# classical detector's 8-corner PnP, the gate-9 stack stage, the amodal corners re-posed through v2's chain -- fits the printed
# corners at z = 0 and gives the centre of the FACE THE CAMERA SEES, GATE_DEPTH_HALF_M nearer (measured: main net - label face
# +0.004 m on 0185 and 0200, GSC - label mid -0.001 m). With MapFusion(point="mid") every face fix is moved GATE_DEPTH_HALF_M
# along the gate normal AWAY from the camera before it is scored, fused or used for the start pose, so everything the filter
# compares with the map is a mid-plane centre, the plane the camera-fitted map holds (MAP_FILES "cam"), whichever side the gate is
# seen from (9t and 9b are flown both ways). point="as_is" (the flown behaviour to 2026-10-29): every fix is used as published.
MID_PLANE_METHODS = ("v2+amodal+pnp+own", "v2+amodal+pnp+head")    # gate_net.AUX_POSE_METHOD, gate_net.AUX_HEAD_METHOD
MID_PLANE_PREFIXES = ("amodal+gsc",)                                # GSC's rows (tools/amodal_corners/gsc: amodal+gsc+k1/k2/k3/full)
POINTS = ("as_is", "mid")


def solves_mid_plane(method, partial=None):
    """True when a fix of this method (or any rank-k partial: GSC is the only publisher of those) measures the mid-plane centre."""
    m = str(method or "")
    return partial is not None or m in MID_PLANE_METHODS or m.startswith(MID_PLANE_PREFIXES)


def point_of(s):
    """'mid' or 'face': the point sighting `s` measures (its own `point` when set, else from its method)."""
    p = getattr(s, "point", None)
    if p in ("mid", "face"):
        return p
    return "mid" if solves_mid_plane(getattr(s, "method", ""), getattr(s, "partial", None)) else "face"


def to_mid_plane(s, cam_offset):
    """Sighting `s` as the mid-plane centre, in place (idempotent: a mid-plane sighting is returned unchanged): a face fix moved
    GATE_DEPTH_HALF_M along its gate normal, oriented away from the camera; without a normal, along the ray from the camera (the
    bearing is unchanged, the range 5 cm longer). The normal, the covariance and the range sigma are those of the fix."""
    if point_of(s) == "mid":
        try:
            s.point = "mid"
        except AttributeError:
            pass
        return s
    pb = np.asarray(s.pos_body, float)
    pc = pb - np.asarray(cam_offset, float).reshape(3)
    n = None if s.normal_body is None else np.asarray(s.normal_body, float)
    if n is not None and np.all(np.isfinite(n)) and float(np.linalg.norm(n)) > 1e-9:
        n = n / float(np.linalg.norm(n))
        if float(n @ pc) < 0.0:
            n = -n
    else:
        r = float(np.linalg.norm(pc))
        n = pc / r if np.isfinite(r) and r > 1e-9 else None
    if n is not None:
        s.pos_body = pb + GATE_DEPTH_HALF_M * n
    try:
        s.point = "mid"
    except AttributeError:
        pass
    return s


_ZERO3 = np.zeros((3, 3))      # map_states: Noise.V's map term when the map's error is a filter state


def map_cov_hv(R, hv):
    """The map's error (h, h, v) world-frame standard deviations as a BODY-frame 3 x 3 covariance, R the body -> world rotation."""
    # R^T diag(h^2, h^2, v^2) R written out element by element (the rows of R are the world axes in the body), so that the C++
    # (map_fusion.cpp map_cov_hv) computes the same products in the same order, bit for bit
    h, v = float(hv[0]), float(hv[1])
    R = np.asarray(R, float)
    return (h * h) * (np.outer(R[0], R[0]) + np.outer(R[1], R[1])) + (v * v) * np.outer(R[2], R[2])


def map_sqrt_hv(R, hv):
    """A square root of map_cov_hv: R^T diag(h, h, v) (3 x 3, body x world), so map_sqrt_hv @ map_sqrt_hv.T = R^T diag(h^2, h^2,
    v^2) R up to rounding. The body-frame map of a unit WORLD-frame map error (gsc-corrsig: MapFusion partial_corr_map="bias").
    One product per element (column j of R^T scaled by (h, h, v)[j]), as map_fusion.cpp map_sqrt_hv."""
    h, v = float(hv[0]), float(hv[1])
    return np.asarray(R, float).T * np.array([h, h, v])


def row_cov_sigmas(C, u):
    """(along, across) 1-sigma (m) of a 3x3 position covariance C about the unit ray u: sqrt(u C u) and the largest across-ray
    axis (the top eigenvalue of C projected off u). None when C or u is not finite. Noise(row_cov=True)."""
    C = np.asarray(C, float).reshape(3, 3)
    u = np.asarray(u, float).reshape(3)
    n = float(np.linalg.norm(u))
    if not (np.all(np.isfinite(C)) and np.isfinite(n) and n > 1e-9):
        return None
    u = u / n
    C = 0.5 * (C + C.T)
    a = float(u @ C @ u)
    P = np.eye(3) - np.outer(u, u)
    w = np.linalg.eigvalsh(P @ C @ P)
    return math.sqrt(max(a, 0.0)), math.sqrt(max(float(w[-1]), 0.0))


class Noise:
    """V of one sighting: sigma_r along the ray, sigma_t across it, an isotropic
    map term (METHOD 4.3). Bearing-only: the ray is uninformative (50 m) and the
    transverse sigma is widened, the blob's centre being the visible red, not the
    gate. `normal_sigma` is sin(normal_sigma_deg), the unit-vector noise
    update_normal_body takes."""

    def __init__(self, k_r=0.03, r_floor=0.3, k_t=0.02, t_floor=0.2, map_sigma=0.5,
                 bearing_sigma_r=50.0, bearing_t_scale=3.0, normal_sigma_deg=5.0,
                 fit_sigma=True, px_safety=3.5, pose_cov=False, cov_scale=1.0, cov_floor_m=0.05, cov_map_sigma=0.15,
                 cov_normal_floor_deg=3.0, map_hv=None, floors_by_method=None, row_cov=False, bearing_t_floor=None,
                 floors_by_prefix=None):
        # floors_by_prefix (gsc-cascade, --gate-map-v3-floors measured; default None: nothing changes): {method prefix: (r_floor,
        # t_floor)}, the floors of every row whose method starts with the prefix -- the cascade's V3 rows ("v3/...",
        # tools/amodal_corners/gsc/cascade/cascade_arms.py) get V3's OWN measured floors (FLOORS_V3), not the main net's.
        # The longest matching prefix wins (a per-method entry "v3/<method>" before the pooled "v3/").
        self.floors_by_prefix = (None if not floors_by_prefix else
                                 {str(k): (float(v[0]), float(v[1])) for k, v in
                                  sorted(floors_by_prefix.items(), key=lambda kv: -len(str(kv[0])))})
        # map_hv (default None: the isotropic map_sigma / cov_map_sigma as always; --gate-map-main-sigma-hv): the map term of the
        # fixed and the measured model as the map's own MEASURED error, world (h, h, v) m (MAP_SIGMA_HV_MEASURED), rotated into
        # the body by the caller (V's map_cov_body, MapFusion: map_cov_hv(eskf.R, map_hv)).
        self.map_hv = None if map_hv is None else (float(map_hv[0]), float(map_hv[1]))
        # floors_by_method (--gate-map-floors method): {method: (r_floor, t_floor)}; a method not in it keeps r_floor / t_floor
        self.floors_by_method = None if floors_by_method is None else {str(k): (float(v[0]), float(v[1])) for k, v in floors_by_method.items()}
        # row_cov (--gate-map-row-cov, det-closemodes; default off): the FIXED model honours a ranged sighting's own measured position
        # covariance (Sighting.pos_cov_body, where the detector published one: the amodal fallback's PnP pose, the gate-9 stack stage)
        # as a LOWER BOUND on its along- and across-ray sigmas. Off, the fixed model reads only its range_sigma_m along the ray and puts
        # k_t x range across it: the amodal own-pose fix (across error 16 cm p90 at 2.4 m on 21 dev logs) was fused at 5 cm across
        # against the 37 cm its own covariance says. Never narrows a sigma; a row without a covariance is untouched.
        self.row_cov = bool(row_cov)
        # bearing_t_floor (det-closemodes3; default None: a bearing-only row's across-ray floor is t_floor, as always): the floor
        # under a BEARING row's across-ray sigma (bearing_t_scale x max(k_t r, floor)). --gate-map-floors measured sets it to the
        # fixed model's 0.20: FLOORS_MEASURED are the p90s of range-TRUSTED ranged rows and were never measured on bearing rows
        # (untrusted fits). Without it a 4.6 m bearing was fused at 0.28 m across instead of 0.60; on gollum_0135 after a 2.7 s
        # gap without fixes (sigma_h 1.8 m) one such bearing cut sigma_h to 0.83 m without correcting the 2-3 m drift, every
        # later ranged fix of gate 1 was refused (NIS 23-27), and the estimate ran 8-10 m off to the end of the log.
        self.bearing_t_floor = None if bearing_t_floor is None else float(bearing_t_floor)
        self.pose_cov, self.cov_scale = bool(pose_cov), float(cov_scale)
        self.cov_floor_m, self.cov_map_sigma = float(cov_floor_m), float(cov_map_sigma)
        # 3 deg (0.5 until 2026-10-22): the measured normal's sigma is the corners' noise through the PnP Jacobian and
        # nothing else; on the closed-loop Gazebo flights of 2026-10-22 (ml_oof_drove, V3 and ML, ranged fixes <= 6 m,
        # where the normal is fused as attitude) the TRUE normal error was 1.4-1.8 deg median, 3-5 deg p90, against a
        # claimed 0.5-0.85 deg (|err| / sigma p90 3.6-4.0). A run of such fixes (V3's v2+pnp+trusted+inner on gate 8 at
        # 2.6-4.3 m: 1.6-3.3 deg off at 0.5-0.85) tilts the attitude ~1.5 deg and the velocity 0.3 m/s, and the 2 s with
        # no usable fix through the stacked gate 9 turnaround then dead-reckons 0.9-1.1 m off (every V3 cell). Replayed
        # floor 0.5 / 1 / 2 / 3 / 5: worst error at gate 9t 0.95 / 0.60-0.73 / 0.25-0.40 / 0.15-0.30 / 0.17-0.32 m
        # (L_v3_e1.13), ML no worse. Only the opt-in pose_cov path reads it (0185's fusion is the fixed model, untouched).
        self.cov_normal_floor_deg = float(cov_normal_floor_deg)
        self.k_r, self.r_floor, self.k_t, self.t_floor, self.map_sigma = k_r, r_floor, k_t, t_floor, map_sigma
        self.bearing_sigma_r, self.bearing_t_scale = bearing_sigma_r, bearing_t_scale
        self.normal_sigma_deg = normal_sigma_deg
        self.normal_sigma = math.sin(math.radians(normal_sigma_deg)) if normal_sigma_deg > 0 else None
        # fit_sigma: size the along-ray sigma from THIS fit's own reprojection error
        # rather than a flat fraction of range (see V). ON since 2026-09-17: on run 0044
        # it improves every metric -- closure 0.89 -> 0.70 m, the worst per-gate bias
        # 1.89 -> 1.14 m, lost 3.61 -> 3.42 s -- and on 0045 it changes nothing to three
        # decimals (that run is lost a third of its length, so few fits are fused at all).
        self.fit_sigma, self.px_safety = bool(fit_sigma), float(px_safety)

    def V(self, s, r=None, u=None, map_cov_body=None):
        """`r` the range and `u` the unit ray FROM THE CAMERA (MapFusion passes
        both, the lever arm taken out); by default the sighting's own vector
        from the body origin, a fraction of a degree off with the measured
        lever arm. `map_cov_body` (with map_hv set): the map term, body frame,
        in place of the isotropic map_sigma / cov_map_sigma."""
        aniso = map_cov_body is not None and self.map_hv is not None
        if aniso and self.pose_cov and s.pos_cov_body is not None:
            return self.cov_scale * s.pos_cov_body + np.eye(3) * self.cov_floor_m ** 2 + np.asarray(map_cov_body, float)
        if self.pose_cov and s.pos_cov_body is not None:
            # THE MEASURED MODEL (default off). The fix's own covariance, from its corners' noise through the PnP Jacobian
            # (pose_uncertainty.py), x cov_scale; added in quadrature: a floor for the model errors the corner noise does not
            # carry (lens, rolling shutter, the lever arm), and the map's own error, which is not the fix's. A fix without a
            # measured covariance, and a bearing that carries a PnP length, keep the fixed model below (a bearing-only row's measured
            # covariance is pose_uncertainty.BearingNoise).
            return self.cov_scale * s.pos_cov_body + np.eye(3) * (self.cov_floor_m ** 2 + self.cov_map_sigma ** 2)
        r = s.range_m if r is None else float(r)
        u = s.pos_body / max(s.range_m, 1e-9) if u is None else np.asarray(u, float)
        r_floor, t_floor = self.r_floor, self.t_floor
        if self.floors_by_method is not None:
            r_floor, t_floor = self.floors_by_method.get(str(getattr(s, "method", "")), (r_floor, t_floor))
        if self.floors_by_prefix is not None:
            m = str(getattr(s, "method", ""))
            for pfx, fl in self.floors_by_prefix.items():
                if m.startswith(pfx):
                    r_floor, t_floor = fl
                    break
        s_t = max(self.k_t * r, t_floor)
        rc = None
        if self.row_cov and s.range_trusted and s.pos_cov_body is not None:
            rc = row_cov_sigmas(s.pos_cov_body, u)
            if rc is not None:
                s_t = max(s_t, rc[1])
        if s.range_trusted:
            if s.range_sigma_m is not None:
                s_r = max(s.range_sigma_m, r_floor)          # the detector's own, DET_PUBLISH_INNER
            elif self.fit_sigma:
                # Everything else gets a flat 3 % of range, so a 0.2 px fit and a 2 px
                # fit of the same gate are weighted alike. The same propagation the
                # inner path already uses (gate_detector, DET_PUBLISH_INNER): a
                # relative pixel error is a relative range error, dr/r = dpx/px, with
                # px the blob's scale (sqrt of its area) and px_safety the measured
                # Monte-Carlo/Jacobian ratio ceiling. k_r * r stays as the floor, so
                # this can only ever widen a marginal fit, never tighten a good one
                # past what the flat model allowed.
                px = math.sqrt(max(s.area_px, 1.0))
                e = s.reproj_px if np.isfinite(s.reproj_px) else 2.0
                s_r = max(self.k_r * r, self.px_safety * r * max(e, 0.5) / px, r_floor)
            else:
                s_r = max(self.k_r * r, r_floor)
            if rc is not None:
                s_r = max(s_r, rc[0])
        else:
            if self.bearing_t_floor is not None:
                s_t = max(self.k_t * r, self.bearing_t_floor)
            s_r, s_t = self.bearing_sigma_r, self.bearing_t_scale * s_t
        if aniso:
            return np.eye(3) * s_t ** 2 + np.outer(u, u) * (s_r ** 2 - s_t ** 2) + np.asarray(map_cov_body, float)
        return np.eye(3) * (s_t ** 2 + self.map_sigma ** 2) + np.outer(u, u) * (s_r ** 2 - s_t ** 2)


    def normal_sigma_of(self, s):
        """(unit-vector sigma or None, heading sigma in rad) for sighting `s`'s normal: the fixed `normal_sigma_deg`, or, with
        pose_cov on and a measured one on the fix, sqrt(cov_scale) x it, never below cov_normal_floor_deg."""
        if self.pose_cov and s.normal_sigma is not None:
            ang = max(self.cov_scale ** 0.5 * s.normal_sigma, math.radians(self.cov_normal_floor_deg))
            return math.sin(ang), ang
        return self.normal_sigma, math.radians(self.normal_sigma_deg)


# ============================================================ recovery ===
class Reloc:
    """The hypothesis list of a lost filter. A hypothesis is a dict:
        gate, side, yaw, p (the drone's world position it implied, at t),
        p_f (the filter's position at t: the odometry link to later frames is
        e.p - p_f), t, n (supporting sightings), gates (set of labels), strikes.
    `update` takes the ranged sightings with a normal of one frame and returns a
    snap dict(p, gates, yaw) when exactly one hypothesis is supported by two or
    more gates (one gate's lookalikes are reborn every frame it stays in view, so
    they never die out; a second gate is what separates them). `n_snap` > 0 also
    snaps a lone single-gate hypothesis after that many sightings -- off by
    default: on the walkabout it snapped to the wrong gate (6 for 3) and the
    filter never came back. `prior_k` > 0 discards candidates further than that
    many sigmas from the filter's position -- off by default: a lost filter's
    sigma understates its drift (1.2 km at sigma 350 m on the walkabout), and
    the prior then discards the truth."""

    def __init__(self, tol_m=1.5, heading_deg=15.0, window_s=3.0, drift_mps=0.35, n_snap=0, prior_k=0.0,
                 yaw_from_filter=False):
        self.tol_m, self.heading = float(tol_m), math.radians(heading_deg)
        self.window_s, self.drift_mps = float(window_s), float(drift_mps)
        self.n_snap, self.prior_k = int(n_snap), float(prior_k)
        # de-rotation: build each hypothesis position with the filter's yaw rather than
        # the gate normal's (see implied_pose). Off until a log ranks it.
        self.yaw_from_filter = bool(yaw_from_filter)
        self.hyps = []

    def reset(self):
        self.hyps = []

    def update(self, sightings, eskf, t, gates, roll, pitch):
        p_f = eskf.p.copy()
        yaw_f = eskf.euler()[2]
        sig_h = float(math.hypot(*np.sqrt(np.diag(eskf.P)[:2])))
        # the odometry link between frames is the filter's own motion; once its
        # velocity is uncertain by more than the tolerance over the link's age the
        # link is noise, and only sightings of the same frame can support a hypothesis
        sig_v = float(math.sqrt(np.trace(eskf.P[3:6, 3:6]) / 3.0))
        self.hyps = [h for h in self.hyps if t - h["t"] <= self.window_s and h["strikes"] < 2]
        for s in sightings:
            cands = []
            for g in gates:
                for side in (1, -1):
                    p_h, yaw_h = implied_pose(s.pos_body, s.normal_body, g, side, roll, pitch,
                                              yaw_filter=yaw_f if self.yaw_from_filter else None)
                    if abs(wrap(yaw_h - yaw_f)) > self.heading:
                        continue
                    if self.prior_k > 0 and np.linalg.norm(p_h - p_f) > self.prior_k * sig_h:
                        continue
                    cands.append((g["label"], side, p_h, yaw_h))
            supported = set()
            for label, side, p_h, yaw_h in cands:
                best, d_best = None, float("inf")
                for i, h in enumerate(self.hyps):
                    age = t - h["t"]
                    if age > 0 and sig_v * age > self.tol_m:
                        continue
                    d = float(np.linalg.norm(p_h - (h["p"] + (p_f - h["p_f"]))))
                    if d <= self.tol_m + self.drift_mps * age and d < d_best:
                        best, d_best = i, d
                if best is None:
                    self.hyps.append(dict(gate=label, side=side, yaw=yaw_h, p=p_h, p_f=p_f.copy(), t=t, n=1,
                                          gates={label}, strikes=0))
                    supported.add(len(self.hyps) - 1)
                else:
                    h = self.hyps[best]
                    h.update(p=p_h, p_f=p_f.copy(), t=t, yaw=yaw_h, n=h["n"] + 1)
                    h["gates"].add(label)
                    supported.add(best)
            for i, h in enumerate(self.hyps):
                if i not in supported:
                    h["strikes"] += 1
        alive = [h for h in self.hyps if h["strikes"] < 2]
        multi = [h for h in alive if len(h["gates"]) >= 2]
        h = None
        if len(multi) == 1:
            h = multi[0]
        elif not multi and len(alive) == 1 and self.n_snap > 0 and alive[0]["n"] >= self.n_snap:
            h = alive[0]
        if h is None:
            return None
        return dict(p=h["p"].copy(), gates=sorted(h["gates"], key=str), yaw=h["yaw"], n=h["n"])


# ============================================================ fusion =====
# True since 2026-09-21: see the joint step in MapFusion._offer_at. NOT a flight option and
# wired to no flag -- False restores the size-then-NIS order for an A/B in a replay or a
# test, which is the only way to put the old and the new association counts side by side.
RANGED_BEATS_BEARING = True


class FrameResult:
    """records: one per sighting of the call, in its order. redo (oosm): the groups an out-of-sequence fusion offered again, as
    [(sightings, records)], oldest first; each record supersedes the one logged for that sighting before (empty otherwise)."""
    __slots__ = ("records", "lost", "reloc", "cap_us", "redo")

    def __init__(self, records, lost, reloc, cap_us, redo=None):
        self.records, self.lost, self.reloc, self.cap_us = records, lost, reloc, cap_us
        self.redo = [] if redo is None else redo


class MapFusion:
    """See the module docstring. `gates` from load_map(); `eskf` an
    eskf15.ESKF15 (landmark_H, joint_landmark_nis, update_landmark_body,
    update_normal_body, rewind_scope, p, P, R, euler).

    `cam_offset` is the camera's lever arm from the body origin (body frame, m;
    None: the drone's calibration, camera_model.CAM_OFFSET_BODY). A sighting's
    `pos_body` already carries it (gate_detector._camera_pos_to_body), so a
    ranged fix is fused as it comes; it matters for what is a RAY: a
    bearing-only sighting's direction starts at the camera, not the body
    origin, and the noise ellipsoid's long axis is that ray."""

    STATUSES = ("matched", "bearing", "no_match", "ambiguous", "duplicate", "normal_tilted", "lost", "unused",
                "near_field", "late")

    def __init__(self, gates, noise=None, reloc=None, att_couple=1.0, tau_c=1.0, assoc_conf=0.99,
                 assoc_margin=5.0, assoc_normal_deg=8.0, bearing_margin=10.0, normal_tilt_max_deg=20.0,
                 lost_sigma_m=3.5, joint=True, bearing_only=True, sigma_p0=1.0, sigma_v0=1.0, snap=True,
                 max_cands=3, max_joint=4, cam_offset=None, normal_max_range_m=0.0, near_field_m=0.0,
                 bearing_range_ratio=0.0, bearing_att_couple=None, partial=False, partial_floor_m=0.05,
                 partial_map_sigma=0.15, stack_margin=13.8, stack_mh=False, reacquire=False, mh_eps=0.02, mh_beta=0.01,
                 mh_prune=0.01, mh_switch=0.6, reacq_window_s=1.0, reacq_min=3, reacq_drift_mps=0.3, reacq_floor_m=0.1, mh_v2=False,
                 alias_consider=False, stack_kind_assoc=False, partial_tau_s=0.0, partial_corr_tau_s=0.0,
                 partial_corr_eta=0.25, partial_corr_consider=False, point="as_is", map_sigma_hv=None,
                 partial_corr_map="iso", map_states=False, capture_epochs=False, oosm_s=0.0,
                 lost_exit_frames=0, lost_exit_margin=13.8):
        # LOST EXIT (default 0 = off: lost is a latch without a snap, what flew; --gate-map-lost-exit-frames): see _lost_exit.
        # lost_exit_margin: NIS by which every other assignment must fit worse than the best one (13.8: a likelihood ratio of
        # 1000, the stack_margin's tie-break), under the filter's own covariance.
        self.lost_exit_frames, self.lost_exit_margin = int(lost_exit_frames), float(lost_exit_margin)
        if self.lost_exit_frames < 0 or not self.lost_exit_margin > 0.0:
            raise ValueError("lost_exit_frames >= 0 (0: off) and lost_exit_margin > 0")
        # OOSM_S (default 0: off; gpn: 0.15, --gate-map-oosm-s; needs capture_epochs): OUT-OF-SEQUENCE FUSION. A group captured
        # before an epoch a fix was already fused at, by at most oosm_s, is not refused as "late"; nor is one behind a group
        # offered but not fused (whose decisions were made without it) left to its epoch alone: the fusion goes back to the
        # state before the first group offered after it (this module's own state, and the filter by its rewind), fuses it, and
        # offers every later group again, oldest first, at its own epoch: what in-order delivery gives (_oosm).
        self.oosm_us = int(round(float(oosm_s) * 1e6))
        if self.oosm_us < 0:
            raise ValueError("oosm_s %r: 0 (off) or a window in s" % (oosm_s,))
        if self.oosm_us and not capture_epochs:
            raise ValueError("oosm_s needs capture_epochs")
        # CAPTURE_EPOCHS (default off: one rewind at the first sighting's t_cap, what flew to 2026-11; on with GPN's fusion,
        # --gate-map-capture-epochs): each capture epoch of a call scored and fused in its own rewind, oldest first, and an
        # epoch older than one a fix was already fused at refused whole, status "late" (offer).
        self.capture_epochs = bool(capture_epochs)
        # POINT ("as_is" default, the module's behaviour to 2026-10-29; --gate-map-point): "mid" moves every face fix to the gate's
        # mid-plane (to_mid_plane) in offer and init_from_gate, so every fix and the map are one point (the block above Noise).
        if point not in POINTS:
            raise ValueError("point %r: one of %s" % (point, POINTS))
        self.point = str(point)
        # MAP_SIGMA_HV (default None: the isotropic partial_map_sigma; --gate-map-sigma-hv, needs partial): the partial updates'
        # map term as the map's measured world-frame (h, h, v) error (MAP_SIGMA_HV_MEASURED), rotated into each row's subspace.
        self.map_sigma_hv = None if map_sigma_hv is None else (float(map_sigma_hv[0]), float(map_sigma_hv[1]))
        if self.map_sigma_hv is not None and not partial:
            raise ValueError("map_sigma_hv needs partial=True")
        self._mcb_part = self._mcb_noise = None     # the frame's body-frame map terms (_offer_at), None when isotropic
        self.gates = list(gates)
        self.P_L = np.array([g["p"] for g in self.gates])
        self.axes = np.array([g["axis"] for g in self.gates])
        self.labels = [g["label"] for g in self.gates]
        if cam_offset is None:
            import camera_model                      # the calibration in force (reads the drone's JSON once)
            cam_offset = camera_model.CAM_OFFSET_BODY
        self.cam_offset = np.asarray(cam_offset, float).reshape(3)
        self.noise = noise if noise is not None else Noise()
        self.reloc = reloc if reloc is not None else Reloc()
        self.att_couple, self.tau_c = float(att_couple), float(tau_c)
        # a replay experiment (tools/pose_unc/estimator_window_replay.py), Python only, None = off: att_couple for the
        # BEARING-only rows alone (0: they move the position and nothing of the attitude)
        self.bearing_att_couple = None if bearing_att_couple is None else float(bearing_att_couple)
        self.assoc_conf, self.assoc_margin, self.bearing_margin = assoc_conf, float(assoc_margin), float(bearing_margin)
        self.assoc_n = math.radians(assoc_normal_deg)
        self.tilt_max = math.sin(math.radians(normal_tilt_max_deg))
        self.lost_sigma_m = float(lost_sigma_m)
        self.joint, self.bearing_only, self.snap = bool(joint), bool(bearing_only), bool(snap)
        # > 0: a BEARING-ONLY sighting matched to a gate the estimate puts within this many
        # metres (its opening's centre, the estimate before the frame's fixes) is not fused,
        # status "near_field": flying through a gate, the part of it in the picture is not its
        # centre, and in Gazebo three in four such bearings were over 10 deg off (the
        # near-field construction's, the blob centroid's, v2's mixed corners'; up to 60 deg),
        # where past 5 m one in 170 was. 0, the module's default, fuses them: what flew through
        # 0185. The board's --gate-map-near-field-m is 2.0 since 2026-10-03
        # (docs/architecture/ros2.md)
        self.near_field_m = float(near_field_m)
        # > 1: a bearing-only sighting whose LENGTH is a PnP range (pnp_length: the far bound's
        # and the normal rule's demotions keep the fit's range) is not matched to an opening it
        # puts more than this many times nearer or further than the estimate does (camera to the
        # opening along the ray, d_along). A bearing is otherwise scored on its direction alone,
        # so a far gate behind a near one on the same ray matches the near one: on the 50 deg
        # racing line (rung 2, 2026-10-14) a 35.5 m fit of a gate behind gate 5 was fused as gate
        # 5 at 9.8 m (NIS 6.6, inside the 11.3 gate) and moved the estimate 0.7 m. 0, the
        # default, scores the direction alone: what flew through 0185 (--gate-map-bearing-range-ratio)
        self.bearing_range_ratio = float(bearing_range_ratio)
        if self.bearing_range_ratio != 0.0 and not self.bearing_range_ratio > 1.0:
            raise ValueError("bearing_range_ratio %r: 0 (off) or above 1" % (bearing_range_ratio,))
        self.sigma_p0, self.sigma_v0 = float(sigma_p0), float(sigma_v0)
        self.max_cands, self.max_joint = int(max_cands), int(max_joint)
        # 0 = fuse the normal as attitude at any range. > 0: past that range a LONE
        # normal gives its heading only (update_yaw); with two ranged gates in the
        # frame the full normal is fused at any range (MonoRace's rule). 2026-09-20:
        # the board's 6.0 became 5.0, the number this module's own comment at the
        # firing site argues for ("a single gate's PnP attitude is unusable past
        # ~5 m") -- see board_vs_checkout.md H3's cheapest test, which names both
        # this and the range_trusted term at that site. The normal
        # scores the association at every range regardless. Measured on run 0044
        # (2026-09-17) WITHOUT an FC attitude channel, withholding it was worse at
        # every range (5 m: closure 235 m, lost 101.5 s), because the normal was the
        # only vision path to attitude once armed; with the FC's roll/pitch fused
        # (eskf15.update_level_fc) the board sets 6 m, the replay 6 m when the log
        # carries MSP_ATTITUDE.
        self.normal_max_range_m = float(normal_max_range_m)
        # PARTIAL MEASUREMENTS (default off; start_sequence --gate-map-partial). Off: a sighting's `partial` is never
        # read and every output is what it was. On: a sighting carrying a Partial is scored with k dof against every
        # opening (a stack's two members also as one mixture), matched by the same assoc_conf gate and assoc_margin, and
        # fused by eskf.update_landmark_body_partial with its OWN covariance plus partial_floor_m and the map's
        # partial_map_sigma in quadrature (the measured model's two terms). Between the two members of a stack a member is
        # chosen only when it wins by stack_margin in NIS (13.8: a likelihood ratio of 1000, the E0 strict tie-break);
        # otherwise, or when the publisher flagged the alias, the stack is fused as a mixture that needs no member.
        self.partial = bool(partial)
        self.partial_floor_m, self.partial_map_sigma = float(partial_floor_m), float(partial_map_sigma)
        self.stack_margin = float(stack_margin)
        self.stacks = stacks_of(self.gates)
        self.n_partial = self.n_partial_accepted = 0
        # TWO-HYPOTHESIS STACK (default off; --gate-map-stack-mh, needs partial): the member of a stack fix is a discrete
        # unknown, so the posterior is a Gaussian sum (Alspach & Sorenson 1972; Reid 1979). The dominant component IS the
        # ESKF; an alternative is a world (p, v) offset from it plus a log-weight (LM_ATT_COUPLE 0: every component has
        # the same P, so a component differs only by its mean). Weights from each frame's predictive likelihoods (a
        # sighting outside a component's gate is clutter, log mh_beta), an image-named member enters as a likelihood
        # (confusion mh_eps), an alternative below mh_prune is dropped, one above mh_switch becomes the dominant (the
        # filter is re-anchored by its offset, P kept). The published state is the dominant: the mixture mean of two
        # members 2.7 m apart is the crossbar. eskf_partial/hypothesis2.md.
        # REACQUIRE (default off; --gate-map-reacquire): refused ranged fixes that agree with each other (>= reacq_min,
        # >= 2 frames, within reacq_window_s) while their consensus fails the filter's own gate mean the filter is
        # overconfident, not that they are wrong: P_pp grows by the consensus correction (rank 1) plus reacq_floor_m^2.
        # MH_V2 (default off; post hoc, hypothesis2.md amendment 2): a spawned alternative always takes its defining
        # sighting, and an unnamed sighting every component puts inside its gate on a member of the same stack is left
        # out of the weights (each component explains it with its own member: no member information).
        self.stack_mh, self.reacquire, self.mh_v2 = bool(stack_mh), bool(reacquire), bool(mh_v2)
        if (self.stack_mh or self.reacquire) and not self.partial:
            raise ValueError("stack_mh / reacquire need partial=True")
        # ALIAS_CONSIDER (default off; round 3, eskf_partial/hypothesis3.md; --gate-map-alias-consider, needs partial): every
        # update fused as a stack MIXTURE (a publisher-flagged alias, or a fold of the two members) treats the stack channel
        # (world position and velocity along the stack axis, the accel bias along it in the body) as Schmidt consider
        # states (eskf.stack_consider_basis): the gate still sees the height uncertainty, the gain along it is zero, so an
        # alias row can neither move the height nor shrink its covariance -- the member ambiguity is one persistent
        # unknown, not white noise. The two-hypothesis bank's offsets take the same projected gain.
        self.alias_consider = bool(alias_consider)
        if self.alias_consider and not self.partial:
            raise ValueError("alias_consider needs partial=True")
        # STACK_KIND_ASSOC (default off; round 3 amendment 1, POST HOC, hypothesis3.md; --gate-map-stack-kind-assoc): a
        # partial whose publisher says it is a stack row is associated only inside that stack -- an alias row only to the
        # stack's mixture, an image-named member only to that member (to either member under stack_mh, where the name is a
        # likelihood). Without it such a row can be fused as any other opening its NIS happens to fit (ho9: a 9b-named row
        # fused as gate 8 under a drifted state), a measurement the publisher itself says is of something else.
        self.stack_kind_assoc = bool(stack_kind_assoc)
        if self.stack_kind_assoc and not self.partial:
            raise ValueError("stack_kind_assoc needs partial=True")
        # PARTIAL_TAU_S (default 0 = off; gsc-stackfus, step3/hypothesis_stackfus.md; --gate-map-partial-tau, needs partial): the
        # error of a partial row is not white from frame to frame. Rows of one track (the opening, or the stack mixture, they are
        # fused to) share a slowly varying error -- the network sees nearly the same view 30 times a second -- measured as
        # rho(lag) ~ exp(-lag / tau) (gsc-stackfus sf_corr.py on r_close cal: lag-1 0.87, 0.29 at 0.5 s, tau 0.42 s). Fused as
        # white noise, N such rows count as N independent measurements: the filter takes their common error for truth and a
        # DRIFTING common error for a velocity (0185 193.2-193.95 s: 23 alias rows inside their own sigma, a 0.02 -> 0.14 m
        # trend, -0.27 m/s of velocity error, 0.37 m at 195.5 s after a 1.3 s blind stretch). For an Ornstein-Uhlenbeck error
        # the information a row adds about a static position, given the previous row of its track dt earlier, is exactly
        # (1 - rho) / (1 + rho) of an independent row's, rho = exp(-dt / tau) (the AR(1) / Markov property: only the last row
        # matters), so each row after the first is fused with its covariance times (1 + rho) / (1 - rho); the first row of a
        # track, or one long after the last, is fused as before. Main-net fixes are untouched (their deweighting is tau_c).
        self.partial_tau_s = float(partial_tau_s)
        if self.partial_tau_s < 0.0 or (self.partial_tau_s > 0.0 and not self.partial):
            raise ValueError("partial_tau_s: >= 0, and > 0 needs partial=True")
        # PARTIAL_CORR (default 0 = off; gsc-corrfus, step3/report_corrfus.md; --gate-map-partial-corr TAU,ETA, needs partial):
        # the correlated part of a partial row's error is ESTIMATED, as augmented filter states (eskf15.ColoredBias), instead
        # of being fused as white noise (off) or discounted by inflating R (partial_tau_s). A row's network error (its own
        # covariance plus the floor, Rn) is split into a white nugget eta * Rn and a correlated part (1 - eta) * Rn carried by
        # u, a unit-variance Ornstein-Uhlenbeck 3-vector in the body frame per TRACK (one per opening; one per stack: 9t, 9b
        # and the mixture are the same physical structure and the same network view) with correlation time tau:
        #     z = U^T pos_body = h(x) + sqrtm((1 - eta) Rn) U^T u + w,   w ~ N(0, eta Rn + map^2 I)
        # so the marginal row covariance is exactly what it is without this (the association and gates see the same
        # numbers for a track's first row), but N rows of one track carry the information an OU + nugget error allows, and a
        # common offset that drifts is learned as u (offset and drift) rather than averaged into p and read as v.
        # tau, eta: the GSC rows' own error model (cf_corr.py, the averaging fit on the whitened residuals; real: r_close
        # cal + gollum 0135 + frodo 0200, never 0185 or g9). partial_corr_consider: u is a Schmidt consider state
        # (carried, never corrected). Exclusive with partial_tau_s (the same correlation, modelled twice) and stack_mh.
        self.partial_corr_tau_s = float(partial_corr_tau_s)
        self.partial_corr_eta = float(partial_corr_eta)
        self.partial_corr_consider = bool(partial_corr_consider)
        if self.partial_corr_tau_s < 0.0 or (self.partial_corr_tau_s > 0.0 and not self.partial):
            raise ValueError("partial_corr_tau_s: >= 0, and > 0 needs partial=True")
        if self.partial_corr_tau_s > 0.0:
            if not 0.0 <= self.partial_corr_eta < 1.0:
                raise ValueError("partial_corr_eta: in [0, 1)")
            if self.partial_tau_s > 0.0 or self.stack_mh:
                raise ValueError("partial_corr_tau_s: not with partial_tau_s or stack_mh")
        # PARTIAL_CORR_MAP (gsc-corrsig 2026-10-29; --gate-map-partial-corr-map; with the bias states only): where the MAP's error
        # goes in a row's model once the network error is split into white + OU. The map error is one fixed world offset per
        # opening (one per 9t/9b stack: 9t is rigid on 9b in the camera map) for the whole flight, with covariance M_w =
        # diag(h^2, h^2, v^2) (map_sigma_hv; isotropic partial_map_sigma^2 I without it). In a row it is U^T R^T e_g.
        #   "iso"   (default, what gsc-corrfus + gsc-integrate did): white, partial_map_sigma^2 I, whatever map_sigma_hv says
        #   "white" white, U^T M_body U with M_body = map_cov_hv(R, map_sigma_hv): _partial_R's own term, so a track's first
        #           row has exactly the marginal covariance it has without the bias states (bit for bit "iso" without map_sigma_hv)
        #   "bias"  its own state: a random CONSTANT per track (eskf15.ColoredBias constant slot, key ("map",) + track), unit
        #           world 3-vector m, H_m = U^T map_sqrt_hv(R, hv), never decayed, never forgotten for silence (own LRU pool);
        #           the white part is eta Rn alone. A track's first row: the same marginal covariance; N rows of one opening carry
        #           the map error once, not N times.
        if partial_corr_map not in PARTIAL_CORR_MAPS:
            raise ValueError("partial_corr_map %r: one of %s" % (partial_corr_map, PARTIAL_CORR_MAPS))
        if partial_corr_map != "iso" and not self.partial_corr_tau_s > 0.0:
            raise ValueError("partial_corr_map %r needs the bias states (partial_corr_tau_s > 0)" % (partial_corr_map,))
        self.partial_corr_map = str(partial_corr_map)
        self._msq_part = None                       # the frame's map_sqrt_hv (partial_corr_map "bias"; _offer_at)
        # MAP STATES (default off; gsc-fbgate 2026-11-03, step3/progress.md "MAPSTATE DESIGN"; --gate-map-states). The map's error
        # at one opening is a random CONSTANT world offset b = Sw u (u unit, Sw = diag(h, h, v) = the noise's measured map term
        # map_hv, MAP_SIGMA_HV_MEASURED), carried as a filter state (eskf15.ColoredBias constant slot, key ("map",) + track: one
        # per opening, one per 9t/9b stack) and seen by EVERY fix of that opening -- full fixes, bearings, partial rows (which
        # then use partial_corr_map "bias", the same slot) -- through H_b = U^T R^T Sw; the white map term leaves their V (Noise.V's
        # map_cov_body = 0), so an opening's first fix has the same marginal covariance and N fixes carry its map error once.
        # A far fix of Y then moves b_Y rather than the drone's pose once b_Y's uncertainty dominates. Association (per-sighting
        # NIS, the joint test, the twins, partial scoring) keeps the white term: identical candidates. The slots are never
        # dropped (the constant pool holds every track): they persist across laps. Each fused record carries the opening's
        # offset after its fix (mo_n, mo_e, mo_d): the filter's estimate of opening X is P_X + b_X, the gate-relative state
        # R^T (P_X + b_X - p).
        self.map_states = bool(map_states)
        self._map_hv = None
        self._msq_map = None                        # the frame's map_sqrt_hv(R, map_hv) (map_states; _offer_at)
        self._cb_slots = 4                          # ColoredBias max_slots (eskf15's default when map_states is off)
        if self.map_states:
            hv = getattr(self.noise, "map_hv", None)
            if hv is None:
                raise ValueError("map_states needs the noise's measured map term (Noise(map_hv=...), --gate-map-main-sigma-hv)")
            if self.partial and not self.partial_corr_tau_s > 0.0:
                raise ValueError("map_states with partial needs the bias states (partial_corr_tau_s > 0)")
            if self.partial_corr_consider:
                raise ValueError("map_states: not with partial_corr_consider (the map states would never be corrected)")
            self._map_hv = (float(hv[0]), float(hv[1]))
            self._cb_slots = max(4, len(self.gates) - len(self.stacks))
            if self.partial:
                self.partial_corr_map = "bias"
        self.mh_eps, self.mh_beta, self.mh_prune, self.mh_switch = float(mh_eps), float(mh_beta), float(mh_prune), float(mh_switch)
        self.reacq_window_s, self.reacq_min = float(reacq_window_s), int(reacq_min)
        self.reacq_drift_mps, self.reacq_floor_m = float(reacq_drift_mps), float(reacq_floor_m)
        self.reset()

    def reset(self):
        self.hist = collections.defaultdict(collections.deque)     # gate_id -> t_cap of accepted fixes
        self.n_offered = self.n_accepted = self.n_bearing = self.n_reloc = self.n_frames = 0
        self.t_last_accepted = None
        self.relocs = []
        self.reloc.reset()
        self.mh_alts, self.mh_lw0, self.mh_t, self.mh_log = [], 0.0, None, []
        self.n_mh_split = self.n_mh_switch = self.n_mh_prune = self.n_reacq = 0
        self.reacq_buf, self.reacq_corr = collections.deque(), np.zeros(3)
        self.part_last = {}                                         # partial_tau_s: track (opening ids) -> t_cap of its last fused row
        self.t_fused_us = None                                      # the newest capture epoch (us) a fix was fused at (offer: "late")
        self.n_late = 0
        self._oosm_log = []                 # oosm: the groups offered within the window, oldest first (_offer_group)
        self.n_oosm = self.n_redo = 0       # oosm: late groups fused out of sequence; later groups offered again for them
        self.exit_run = None                # lost exit: the run of unique frames so far (gate, n, t, d) or None
        self.n_lost_exit = 0                # lost exits taken
        self.lost_exits = []                # each: dict(t, gate (label), sig_h_before)

    def map_point(self, s):
        """Sighting `s` in this fusion's point convention, in place (point "mid": to_mid_plane; "as_is": untouched). Idempotent."""
        if self.point == "mid":
            to_mid_plane(s, self.cam_offset)
        return s

    def _partial_ou(self, gs, t_cap):
        """partial_tau_s: the covariance factor (1 + rho) / (1 - rho) of a row on track gs, rho = exp(-dt / tau) with dt since the
        track's last fused row (1.0 when off, for the first row of a track, or when rho is negligible)."""
        if self.partial_tau_s <= 0.0:
            return 1.0
        t0 = self.part_last.get(tuple(gs))
        if t0 is None:
            return 1.0
        # |dt|: a row captured before the track's last (never in capture order) is as correlated with it as one after
        rho = math.exp(-max(abs(t_cap - t0), 1e-3) / self.partial_tau_s)
        return (1.0 + rho) / (1.0 - rho) if rho > 1e-6 else 1.0

    def lost_s(self, t_now):
        return float("inf") if self.t_last_accepted is None else float(t_now) - self.t_last_accepted

    def init_from_gate(self, sightings, eskf, label, roll, pitch, max_range_m=12.0, max_reproj_px=1.0):
        """The start pose from the largest clean ranged sighting of `label` (the gate the
        drone is placed facing): position and heading from the PnP plus the map, roll and
        pitch as given, P to the initialisation sigmas. MonoRace's 'stationary, once,
        pre-flight'. The box prior is only the fallback: run 0045's drone sat 3.7 m and
        20 deg from the box centre and a 1 m prior never let a gate match. Returns the
        init record or None when no sighting qualifies."""
        from aigp.rotations import euler_to_quat
        for s in sightings:
            self.map_point(s)                        # the PnP's point is the map's (point "mid": the mid-plane, as offer)
        best = pad_candidate(sightings, max_range_m, max_reproj_px)
        if best is None:
            return None
        g = self.gates[self.labels.index(str(label))]
        nb = np.asarray(best.normal_body, float)
        if float(nb @ best.pos_body) > 0:            # a planar PnP normal's sign is not guaranteed
            nb = -nb
        p, yaw = implied_pose(best.pos_body, nb, g, 1, roll, pitch)   # side +1: the approach side
        import eskf15
        eskf.reanchor(p=p, v=np.zeros(3), q=euler_to_quat(roll, pitch, yaw),
                      sigma_p=self.sigma_p0, sigma_v=self.sigma_v0,
                      sigma_yaw=eskf15.SIGMA_Y0, why="start pose from gate 1")
        return dict(t=float(best.t_cap), frame=int(best.frame), gate=g["label"], p0=eskf.p.copy(),
                    yaw0_deg=math.degrees(yaw), range_m=float(best.range_m))

    def start_lost(self, eskf):
        """No clean sighting of the start gate before liftoff: the drone is not where
        the box says (run 0045 sat 3.7 m and 20 deg off, its only ranged gate 24 m away),
        so the pose is unknown -- position sigma 50 m, heading 180 deg -- and the
        relocaliser runs without its heading prune until two gates place it (0045:
        gates 1+6 at 16 s)."""
        eskf.reanchor(sigma_p=50.0, sigma_yaw=math.pi, why="LOST start")
        self.reloc.heading = math.pi

    def reset_pose(self, eskf, p_new):
        """Position and velocity to the relocalised values, their covariance to the
        initialisation values; attitude and biases untouched."""
        eskf.reanchor(p=p_new, v=np.zeros(3), sigma_p=self.sigma_p0,
                      sigma_v=self.sigma_v0, why="relocalised")

    def _ray(self, s):
        """(range, unit direction) of a sighting from the CAMERA: its body
        vector less the lever arm."""
        pc = s.pos_body - self.cam_offset
        r = max(float(np.linalg.norm(pc)), 1e-9)
        return r, pc / r

    def _gate_m(self, p, g):
        """The distance from `p` (NED) to opening g's centre (squares as products: the C++ twin
        computes the same doubles)."""
        dx, dy, dz = (float(self.P_L[g][k]) - float(p[k]) for k in range(3))
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def _deweight(self, g, t_cap):
        if self.tau_c <= 0.0:
            return 1.0
        h = self.hist[g]
        while h and t_cap - h[0] > self.tau_c:
            h.popleft()
        return 1.0 + len(h)

    def offer(self, sightings, eskf, t_now, level_rp=None):
        """One call's sightings. Call under the estimator's lock.

        Everything -- scoring, the lost/relocalisation decision, fusion -- runs on the
        filter rewound to the capture epoch, so what is decided does not depend on how
        late the frame arrives (the board fuses 150-300 ms after capture, a replay at
        once; 2026-09-19). A frame captured before the last reset or the rewind buffer
        is dropped whole (status "stale").

        With capture_epochs (default off: the whole call at its first sighting's epoch, as flown):
        EACH SIGHTING AT ITS OWN t_cap (gsc-integrate; step3/report_time.md section 5). The
        sightings are grouped by capture epoch and each group is scored and fused in its own
        rewind at that epoch, oldest first -- a row of an earlier picture handed in with this
        frame's (an asynchronous fallback) is fused where it was captured, not at this frame's
        time. One group (every caller to date) is exactly the one rewind it always was.

        NO LATE ROW ERASES A NEWER FIX. The filter's rewind replays the IMU and the pad's
        updates but NOT earlier vision updates (eskf15.rewind_scope), so fusing at an epoch
        BEFORE one a fix was already fused at would re-propagate from the older state and
        silently drop that newer correction. Such a group is not fused: status "late",
        counted in n_late, never silent. A producer whose rows may arrive after a newer
        frame's must deliver them in capture order (or the filter needs an update log).

        The records come back in the order of `sightings`; cap_us is the newest group's."""
        self.n_frames += 1
        if not sightings:
            return FrameResult([], False, None, None)
        for s in sightings:
            self.map_point(s)
        if not self.capture_epochs:                     # as flown: the call at its first sighting's epoch, no "late" rule
            return self._offer_group(sightings, eskf, int(round(float(sightings[0].t_cap) * 1e6)), level_rp)
        groups = collections.OrderedDict()
        for i, s in enumerate(sightings):
            groups.setdefault(int(round(float(s.t_cap) * 1e6)), []).append(i)
        if len(groups) == 1:
            (cap_us, _), = groups.items()
            return self._offer_group(sightings, eskf, cap_us, level_rp)
        records, lost, hit, cap_last, redo = [None] * len(sightings), False, None, None, []
        for cap_us in sorted(groups):
            idx = groups[cap_us]
            res = self._offer_group([sightings[i] for i in idx], eskf, cap_us, level_rp)
            for i, rec in zip(idx, res.records):
                records[i] = rec
            lost = lost or res.lost
            hit = res.reloc if res.reloc is not None else hit
            cap_last = cap_us
            redo += res.redo
        return FrameResult(records, lost, hit, cap_last, redo)

    def _offer_group(self, sightings, eskf, cap_us, level_rp):
        """One capture epoch's sightings: refused whole as "late" when a fix was already fused at a newer epoch, else scored and
        fused in one rewind at cap_us (what offer did for every frame until 2026-10-29)."""
        cap_s = float(sightings[0].t_cap)
        late = self.capture_epochs and self.t_fused_us is not None and cap_us < self.t_fused_us
        # oosm: also a group behind one offered but not fused (none of its rows accepted): that group's decisions were made
        # without this one, so it is offered again too
        if self.oosm_us and (late or any(e[0] > cap_us for e in self._oosm_log)) and self._oosm_ok(eskf, cap_us):
            return self._oosm(sightings, eskf, cap_us, level_rp)
        if late:
            sig_h = float(math.hypot(*np.sqrt(np.diag(eskf.P)[:2])))
            records = []
            for s in sightings:
                self.n_offered += 1
                self.n_late += 1
                rec = self._new_record(s, sig_h)
                rec["status"] = "late"
                records.append(rec)
            return FrameResult(records, False, None, cap_us)
        if self.oosm_us:                                # the group as offered and this module's state before it (_oosm)
            self._oosm_log.append((cap_us, [copy.deepcopy(s) for s in sightings], level_rp, self._state()))
        with eskf.rewind_scope(cap_us):
            p0 = np.array(eskf.p, float) if self.reacquire else None
            res = self._offer_at(sightings, eskf, cap_s, cap_us, level_rp, eskf.is_stale(cap_us))
            if self.reacquire:
                self.reacq_corr = self.reacq_corr + (np.array(eskf.p, float) - p0)   # every correction this frame applied
        if res.reloc is not None or any(r["accepted"] for r in res.records):
            self.t_fused_us = cap_us if self.t_fused_us is None else max(self.t_fused_us, cap_us)
        if self.oosm_us and self.t_fused_us is not None:
            lo = self.t_fused_us - self.oosm_us        # nothing older can be fused out of sequence any more
            while self._oosm_log and self._oosm_log[0][0] < lo:
                self._oosm_log.pop(0)
        return res

    # the state _offer_group changes besides the filter's: what an out-of-sequence fusion restores
    _STATE = ("hist", "n_offered", "n_accepted", "n_bearing", "n_reloc", "t_last_accepted", "relocs", "reloc", "mh_alts",
              "mh_lw0", "mh_t", "mh_log", "n_mh_split", "n_mh_switch", "n_mh_prune", "n_reacq", "reacq_buf", "reacq_corr",
              "part_last", "t_fused_us", "n_late", "n_partial", "n_partial_accepted", "exit_run", "n_lost_exit", "lost_exits")

    def _state(self):
        return copy.deepcopy({k: getattr(self, k) for k in self._STATE})

    def _oosm_ok(self, eskf, cap_us):
        """oosm: a late group can be fused out of sequence -- inside the window, every group offered after it still logged,
        and the filter's buffer still holding its epoch (no reset since, not stale)."""
        t_f = cap_us if self.t_fused_us is None else self.t_fused_us
        if not self.oosm_us or t_f - cap_us > self.oosm_us or eskf.is_stale(cap_us):
            return False
        later = [e for e in self._oosm_log if e[0] > cap_us]
        return bool(later) and later[-1][0] >= t_f

    def _oosm(self, sightings, eskf, cap_us, level_rp):
        """Fuse a late group where it was captured. This module goes back to its state before the first group offered after
        it; the group is offered (the filter rewinds to cap_us, before those groups' fixes, and its replay drops them); then
        each later group is offered again at its own epoch, oldest first. Each decision is then the one in-order delivery
        makes: the same state at every epoch, the same inputs. The later groups' new records come back in FrameResult.redo."""
        later = [e for e in self._oosm_log if e[0] > cap_us]
        st = later[0][3]
        self._oosm_log = [e for e in self._oosm_log if e[0] <= cap_us]   # a group of the same epoch stays before it
        n_oosm, n_redo = self.n_oosm + 1, self.n_redo + len(later)
        for k, v in st.items():
            setattr(self, k, copy.deepcopy(v))
        res = self._offer_group(sightings, eskf, cap_us, level_rp)
        redo = list(res.redo)
        for c_us, ss, lrp, _ in later:
            r = self._offer_group(ss, eskf, c_us, lrp)
            redo += r.redo + [(ss, r.records)]
            res.lost = res.lost or r.lost
            if r.reloc is not None:
                res.reloc = r.reloc
        self.n_oosm, self.n_redo = n_oosm, n_redo
        res.redo = redo
        return res

    def _new_record(self, s, sig_h):
        return dict(t_cap=s.t_cap, frame=s.frame, det=s.det, method=s.method, range_m=s.range_m,
                    reproj_px=s.reproj_px, bearing=not s.range_trusted, gate="", gate_id=-1,
                    nis=np.nan, nis2=np.nan, nis_normal=np.nan, nis_joint=np.nan, nis_f=np.nan, status="",
                    accepted=False, inflate=np.nan, deweight=np.nan, dp=np.nan, dth_deg=np.nan,
                    r_n=np.nan, r_e=np.nan, r_d=np.nan, normal_ok=None, sig_h=sig_h, lost=False,
                    n_hyp=len(self.reloc.hyps), reloc=False,
                    v_nn=np.nan, v_ne=np.nan, v_nd=np.nan, v_ee=np.nan, v_ed=np.nan, v_dd=np.nan)

    def _lost_exit(self, usable, eskf, cap_s):
        """LOST EXIT: ([(s, rec)], gate label, normal scale in rad) when this lost frame leaves the latch, else None.

        Why the latch: once lost, nothing is matched, so nothing is fused and the sigma only grows -- without a snap
        (--gate-map-reloc land, the flight default) the filter never comes back, and a blind spell past ~8 s (sigma_h
        6 m; the longest real one is 3.9 s) ends the flight on dead reckoning. Lost does not mean the covariance is wrong:
        over real blind spells it is honest (0.86 m stated, 0.80 m real). What a large sigma costs is IDENTITY -- the
        opening the estimate puts nearest may not be the one seen. So the exit asks exactly that question, under the
        filter's own covariance, and abstains unless the answer is clear:

        * candidates: ranged rows with a normal (full 3-D fixes). A bearing or a partial (GSC part_k 1-2: U^T(p - h0) only)
          does not fix the position along its unconstrained directions and never opens the exit.
        * each candidate scored against EVERY opening as the normal path does (NIS on S = H P H^T + V, whose H carries
          the attitude, so the yaw's uncertainty is in it), plus the normal's angle to the axis over the normal path's
          scale WIDENED by the filter's world-yaw variance (a lost filter's heading is not the 8 deg the scale assumes;
          with a heading sigma of pi -- a LOST start -- the normal says nothing and the test is position-only). A
          candidate whose best opening is outside the normal path's gate (chi2(assoc_conf, 4)) is neither evidence nor
          veto; the rest (the max_joint largest) are the frame's rows.
        * unique: the frame's rows are assigned to distinct openings JOINTLY (eskf.joint_landmark_nis, the normal path's
          joint test: the shared pose error cancels, a relative mismatch does not -- two gates in view separate what one
          cannot). The best full assignment must pass the joint gate and every other one be at least lost_exit_margin
          worse; else the frame is AMBIGUOUS and abstains (so does a frame whose rows fit no assignment together). With
          one row this is that row's best opening against its next. An abstaining frame neither extends a run nor ends it.
        * persistence: lost_exit_frames such frames (abstaining frames between them count for nothing) that keep the run's
          anchor opening (the one its first frame's
          largest row was assigned) assigned, each implying the same correction (map position less R pos_body less the
          estimate, of the anchor's row) within Reloc's tol_m + drift_mps x age, within window_s.

        On the last frame of the run its rows are returned, with the widened normal scale, and go through the normal path
        on that scale (on the 8 deg one a row could leave LOST and be refused as no_match, frame after frame): the scoring,
        joint test, twins, NIS-gated Kalman update -- no reset, no bypass -- so the position, the velocity (by its cross-covariance
        with the drift) and the attitude are corrected as the filter's own uncertainty says.
        Nothing here runs on a frame that is not lost, so a run that never goes lost is unchanged bit for bit."""
        R, P = eskf.R, eskf.P
        n_g = len(self.gates)
        # the filter's world-yaw variance: r2 P_thth r2^T, r2 = R's third row (dtheta is the body-frame error)
        pyy = 0.0
        for i in range(3):
            for j in range(3):
                pyy = pyy + float(R[2, i]) * float(P[6 + i, 6 + j]) * float(R[2, j])
        s_n2 = self.assoc_n * self.assoc_n + pyy
        gate_nis = chi2(self.assoc_conf, 4)
        rows = []                                       # (s, rec, score, nn, V)
        for s, rec in usable:
            if not s.range_trusted or s.normal_body is None:
                continue
            r_cam, u = self._ray(s)
            n_w = R @ s.normal_body
            V = self.noise.V(s, r=r_cam, u=u, map_cov_body=self._mcb_noise)
            score, nn = np.full(n_g, np.inf), np.zeros(n_g)
            for g in range(n_g):
                H, h0 = eskf.landmark_H(self.P_L[g])
                S = H @ eskf.P @ H.T + V
                r = s.pos_body - h0
                try:
                    nis = float(r @ np.linalg.solve(S, r))
                except np.linalg.LinAlgError:
                    continue
                ang = math.acos(min(1.0, abs(float(n_w @ self.axes[g]))))
                nn[g] = ang * ang / s_n2
                score[g] = nis + nn[g]
            if not any(score[g] <= gate_nis for g in range(n_g)):
                continue                                # fits no opening: neither evidence nor veto
            rows.append((s, rec, score, nn, V))
        if not rows:
            return None
        rows = sorted(rows, key=lambda x: -x[0].area_px)[:self.max_joint]

        def assignments(bound):
            """Every assignment of the rows to distinct openings each row scores within `bound` of: (nis_j, assign), in
            itertools.product order."""
            out = []
            for assign in itertools.product(*[[g for g in range(n_g) if x[2][g] <= bound] for x in rows]):
                if len(set(assign)) < len(assign):
                    continue
                items, extra = [], 0.0
                for x, g in zip(rows, assign):
                    items.append((x[0].pos_body, self.P_L[g], x[4]))
                    extra += x[3][g]
                nis_j, _ = eskf.joint_landmark_nis(items)
                out.append((nis_j + extra, assign))
            return out

        def best_of(cands, skip=None):
            b = None
            for c in cands:
                if c[1] != skip and (b is None or c[0] < b[0]):
                    b = c
            return b

        # an abstaining frame (no joint fit, or a rival) neither extends the run nor ends it: it says nothing about it
        first = best_of(assignments(gate_nis))
        if first is None or not first[0] <= chi2(self.assoc_conf, 4 * len(rows)):
            return None
        # a rival within the margin: every row of it scores below first + margin (a joint NIS bounds each row's own)
        rival = best_of(assignments(first[0] + self.lost_exit_margin), skip=first[1])
        if rival is not None and rival[0] - first[0] < self.lost_exit_margin:
            return None
        # the run's anchor: the opening it started on while this frame still sees it, else the largest row's
        run = self.exit_run
        k = 0
        if run is not None and run["gate"] in first[1]:
            k = first[1].index(run["gate"])
        b, s = first[1][k], rows[k][0]
        d = self.P_L[b] - R @ s.pos_body - eskf.p
        n = 1
        if run is not None and run["gate"] == b:
            age = cap_s - run["t"]
            if age <= self.reloc.window_s and float(np.linalg.norm(d - run["d"])) <= self.reloc.tol_m + self.reloc.drift_mps * age:
                n = run["n"] + 1
        if n < self.lost_exit_frames:
            self.exit_run = dict(gate=b, n=n, t=cap_s, d=d)
            return None
        self.exit_run = None
        return [(s_, rec_) for s_, rec_ in usable if any(s_ is x[0] for x in rows)], self.labels[b], math.sqrt(s_n2)

    def _offer_at(self, sightings, eskf, cap_s, cap_us, level_rp, stale):
        roll, pitch = level_rp if level_rp is not None else eskf.euler()[:2]
        lvl = rot_level(roll, pitch)
        sig_h = float(math.hypot(*np.sqrt(np.diag(eskf.P)[:2])))
        # the map's measured error in the body at this epoch (None: the isotropic terms, as always)
        self._mcb_part = None if self.map_sigma_hv is None else map_cov_hv(eskf.R, self.map_sigma_hv)
        self._mcb_noise = None if getattr(self.noise, "map_hv", None) is None else map_cov_hv(eskf.R, self.noise.map_hv)
        if self.map_states:                             # map states: every fix's map of its opening's offset at this epoch
            self._msq_map = map_sqrt_hv(eskf.R, self._map_hv)
        if self.partial_corr_map == "bias":            # the map error's own state: its body-frame map at this epoch
            if self.map_states:
                self._msq_part = self._msq_map
            else:
                hv = self.map_sigma_hv if self.map_sigma_hv is not None else (self.partial_map_sigma, self.partial_map_sigma)
                self._msq_part = map_sqrt_hv(eskf.R, hv)
        records, usable = [], []
        for s in sightings:
            self.n_offered += 1
            rec = self._new_record(s, sig_h)
            records.append(rec)
            if stale:
                rec["status"] = "stale"
                continue
            if not np.all(np.isfinite(s.pos_body)) or s.range_m < 1e-3:
                rec["status"] = "unused"
                continue
            if not s.range_trusted and not self.bearing_only:
                rec["status"] = "unused"
                continue
            if s.normal_body is not None:
                n = s.normal_body / max(np.linalg.norm(s.normal_body), 1e-9)
                if abs(float((lvl @ n)[2])) > self.tilt_max:
                    rec["status"] = "normal_tilted"
                    continue
                s.normal_body = n
            usable.append((s, rec))
        partials = []
        if self.partial:
            partials = [(s, rec) for s, rec in usable if getattr(s, "partial", None) is not None]
            usable = [(s, rec) for s, rec in usable if getattr(s, "partial", None) is None]

        lost = sig_h > self.lost_sigma_m
        hit = None
        scale_n = self.assoc_n                          # the normal's scale: an exit frame's is the one that let it out
        if lost:
            ranged = [s for s, _ in usable if s.range_trusted and s.normal_body is not None]
            hit = self.reloc.update(ranged, eskf, cap_s, self.gates, roll, pitch)
            for rec in records:
                rec["n_hyp"] = len(self.reloc.hyps)
                rec["lost"] = True
                rec["reloc"] = hit is not None
            if hit is not None and self.snap:
                self.exit_run = None
                self.n_reloc += 1
                self.relocs.append(dict(t=cap_s, gates=hit["gates"], p=hit["p"].copy(),
                                        jump=float(np.linalg.norm(hit["p"] - eskf.p)), sig_h_before=sig_h))
                self.reset_pose(eskf, hit["p"])
                self.reloc.reset()
            else:
                ex = self._lost_exit(usable, eskf, cap_s) if self.lost_exit_frames > 0 else None
                if ex is None:
                    for _, rec in usable + partials:
                        rec["status"] = "lost"
                    return FrameResult(records, True, hit, cap_us)
                # the exit: this frame's unique rows go on through the normal path below; the rest of the frame waits
                keep, label, scale_n = ex
                for s, rec in usable + partials:
                    if not any(s is k for k, _ in keep):
                        rec["status"] = "lost"
                usable, partials = keep, []
                self.n_lost_exit += 1
                self.lost_exits.append(dict(t=cap_s, gate=label, sig_h_before=sig_h))
        elif self.exit_run is not None:
            self.exit_run = None

        # ---- two-hypothesis stack / re-acquisition: weights, switch, prune, widened gate -- before any association
        if self.partial and (self.stack_mh or self.reacquire):
            self._mh_pre(usable, partials, eskf, cap_s, records)

        # ---- score every sighting against every opening
        R = eskf.R
        n_g = len(self.gates)
        scored = []
        off = self.cam_offset
        for s, rec in usable:
            # the ray from the CAMERA: the sighting less the lever arm
            r_cam, u = self._ray(s)
            n_w = None if s.normal_body is None else R @ s.normal_body
            score, nis_n, pbs, Vs = np.full(n_g, np.inf), np.zeros(n_g), [None] * n_g, [None] * n_g
            for g in range(n_g):
                H, h0 = eskf.landmark_H(self.P_L[g])
                if s.range_trusted:
                    pb, V = s.pos_body, self.noise.V(s, r=r_cam, u=u, map_cov_body=self._mcb_noise)
                else:
                    # the gate's predicted vector from the camera projected onto
                    # the ray: the innovation is then purely transverse,
                    # |h0 - off| sin(theta). A gate predicted behind the ray (or
                    # beside it) cannot be this blob.
                    hc = h0 - off
                    d_along = float(u @ hc)
                    if d_along <= 0.5 * float(np.linalg.norm(hc)):
                        continue
                    if (self.bearing_range_ratio > 0.0 and pnp_length(s)
                            and abs(math.log(r_cam / d_along)) > math.log(self.bearing_range_ratio)):
                        continue                    # its own range says another gate (bearing_range_ratio)
                    pb, V = off + u * d_along, self.noise.V(s, r=d_along, u=u, map_cov_body=self._mcb_noise)
                S = H @ eskf.P @ H.T + V
                r = pb - h0
                try:
                    nis = float(r @ np.linalg.solve(S, r))
                except np.linalg.LinAlgError:
                    continue
                if n_w is not None:
                    ang = math.acos(min(1.0, abs(float(n_w @ self.axes[g]))))
                    nis_n[g] = (ang / scale_n) ** 2
                score[g], pbs[g], Vs[g] = nis + nis_n[g], pb, V
            dof = 3 if n_w is None else 4
            gate_nis = chi2(self.assoc_conf, dof)
            order = np.argsort(score)
            best = int(order[0])
            # a map of one opening (the cage, 2026-12-08) has no runner-up: nis2 NaN, as the partial path's (map_fusion.cpp's twin;
            # there order[1] read past the end: Gimli 0040_auto's estimator_node SIGSEGV)
            nis2 = float(score[int(order[1])]) if len(order) > 1 else np.nan
            rec.update(nis=float(score[best]), nis2=nis2, nis_normal=float(nis_n[best]),
                       gate=self.labels[best], gate_id=best)
            cands = [int(g) for g in order[:self.max_cands] if score[g] <= gate_nis]
            if not cands:
                rec["status"] = "no_match"
                continue
            scored.append(dict(s=s, rec=rec, score=score, nis_n=nis_n, pbs=pbs, Vs=Vs, cands=cands, dof=dof))

        # ---- twins: two sightings of ONE gate in a frame are one measurement, not two.
        # v2 publishes a gate twice on ~5 % of course frames (from 17 m on Frodo 0191, on
        # 99 %); in the joint test below the best assignment and its permutation scored
        # alike, both copies read `ambiguous`, and neither was fused -- 0160 lost 83 frames'
        # fixes to it, 0191 all but 22. Settled HERE, before the joint, by one rule: among
        # the sightings whose best candidate is the same gate, the tightest fit (lowest
        # reprojection error; a bearing-only copy loses to a ranged one) is the frame's
        # sighting of that gate and the rest are its `duplicate`s. Not by NIS: a looser fit
        # has the wider V and so the LOWER NIS, which would pick the worse copy (2026-09-21).
        by_gate = {}
        for d in scored:
            by_gate.setdefault(d["cands"][0], []).append(d)
        for g, ds in by_gate.items():
            if len(ds) < 2:
                continue
            ds.sort(key=lambda d: (not d["s"].range_trusted,
                                   d["s"].reproj_px if np.isfinite(d["s"].reproj_px) else math.inf, d["rec"]["nis"]))
            for d in ds[1:]:
                d["rec"].update(gate=self.labels[g], gate_id=g, nis=float(d["score"][g]), status="duplicate")
        scored = [d for d in scored if d["rec"]["status"] != "duplicate"]

        # ---- joint compatibility over the frame's candidates
        decided = set()
        if self.joint and len(scored) >= 2:
            sub = sorted(scored, key=lambda d: -d["s"].area_px)[:self.max_joint]
            kept = []
            for assign in itertools.product(*[d["cands"] + [None] for d in sub]):
                used = [g for g in assign if g is not None]
                if not used or len(set(used)) != len(used):
                    continue
                items, extra, dof = [], 0.0, 0
                for d, g in zip(sub, assign):
                    if g is None:
                        continue
                    items.append((d["pbs"][g], self.P_L[g], d["Vs"][g]))
                    extra += d["nis_n"][g]
                    dof += d["dof"]
                nis_j, _ = eskf.joint_landmark_nis(items)
                nis_j += extra
                if nis_j <= chi2(self.assoc_conf, dof):
                    n_rng = (sum(1 for d, g in zip(sub, assign) if g is not None and d["s"].range_trusted)
                             if RANGED_BEATS_BEARING else 0)
                    kept.append((len(used), nis_j, assign, n_rng))
            if kept:
                # RANGED BEATS BEARING-ONLY, BEFORE THE AMBIGUITY TEST (2026-09-21). Among
                # assignments of the same size the one that uses more RANGED sightings wins,
                # and only an assignment with the same number of them can be its runner-up.
                # Until now the order was size then NIS, so "the ranged gate-1 fit is gate 1"
                # and "that corner-less blob beside it is gate 1" were two equal-size rivals a
                # few NIS apart: both `ambiguous`, gate 1 unfused -- and the dedup below, which
                # has always preferred the ranged sighting, never saw them because it runs
                # AFTER this test. A bearing constrains two directions, a ranged fit three
                # plus the normal, and passes a far tighter individual gate to get here; the
                # bearing claiming the same opening is the weaker evidence, not a tie.
                # MEASURED on Frodo 0164's pad under the 18 m ceiling (gate 3, 26 m, demoted
                # to a bearing): without this the pad is 9.7 m north by liftoff with gate 1's
                # 8.1 m fits labelled gate 2; docs/COURSE_TEST.md "The 18 m ceiling".
                kept.sort(key=lambda k: (-k[0], -k[3], k[1]))
                card, nis_best, best, n_rng_best = kept[0]
                # the runner-up of the same size AND the same ranged count: a sighting it
                # assigns elsewhere is ambiguous only if the runner-up fits nearly as well
                runner = next((k for k in kept[1:] if k[0] == card and k[3] == n_rng_best), None)
                close = runner is not None and runner[1] - nis_best < self.assoc_margin
                for i, d in enumerate(sub):
                    g = best[i]
                    d["rec"]["nis_joint"] = float(nis_best)
                    decided.add(id(d))
                    if g is None or (close and runner[2][i] != g):
                        d["rec"]["status"] = "ambiguous"
                        continue
                    d["rec"].update(gate=self.labels[g], gate_id=g, nis=float(d["score"][g]), nis_normal=float(d["nis_n"][g]),
                                    status="bearing" if not d["s"].range_trusted else "matched")
        for d in scored:
            if id(d) in decided:
                continue
            g, sc = d["cands"][0], d["score"]
            order = np.argsort(sc)
            margin = self.bearing_margin if not d["s"].range_trusted else self.assoc_margin
            if len(order) > 1 and float(sc[order[1]] - sc[order[0]]) < margin:   # no rival on a one-opening map: never ambiguous
                d["rec"]["status"] = "ambiguous"
            else:
                d["rec"].update(gate=self.labels[g], gate_id=g, status="bearing" if not d["s"].range_trusted else "matched")

        # ---- one sighting per gate: the ranged one, then the lower score
        matched = sorted([d for d in scored if d["rec"]["status"] in ("matched", "bearing")],
                         key=lambda d: (not d["s"].range_trusted, d["rec"]["nis"]))
        seen = set()
        for d in matched:
            if d["rec"]["gate_id"] in seen:
                d["rec"]["status"] = "duplicate"
                continue
            seen.add(d["rec"]["gate_id"])

        # ---- partial sightings: scored here, on the same pre-fusion state as the rest of the frame
        pscored = self._score_partials(partials, eskf) if partials else []

        # ---- fuse (the filter is at the capture epoch: offer's rewind_scope)
        n_ranged = sum(1 for d in matched if d["rec"]["status"] == "matched")
        p_cap = eskf.p.copy()                           # the estimate before this frame's fixes
        for d in matched:
            s, rec, g = d["s"], d["rec"], d["rec"]["gate_id"]
            if rec["status"] == "duplicate":
                continue
            if not s.range_trusted and self.near_field_m > 0.0 and self._gate_m(p_cap, g) < self.near_field_m:
                rec["status"] = "near_field"            # a bearing on the gate being flown through
                continue
            if s.range_trusted:
                pb, V = s.pos_body, d["Vs"][g]
                if self.map_states:                     # the fix's white part: the map's error is its opening's state
                    r_cam, u = self._ray(s)
                    V = self.noise.V(s, r=r_cam, u=u, map_cov_body=_ZERO3)
            else:
                _, h0 = eskf.landmark_H(self.P_L[g])
                _, u = self._ray(s)
                d_along = max(float(u @ (h0 - off)), 0.1)
                pb, V = off + u * d_along, self.noise.V(s, r=d_along, u=u,
                                                        map_cov_body=_ZERO3 if self.map_states else self._mcb_noise)
            f = self._deweight(g, cap_s)
            rec["deweight"] = f
            Vw = eskf.R @ (f * V) @ eskf.R.T           # what the fix was fused with, in the world (map_adjust.py)
            rec["v_nn"], rec["v_ne"], rec["v_nd"], rec["v_ee"], rec["v_ed"], rec["v_dd"] = \
                Vw[0, 0], Vw[0, 1], Vw[0, 2], Vw[1, 1], Vw[1, 2], Vw[2, 2]
            mh_pre = (self._mh_before(eskf, pb, np.eye(3), f * V, (g,), None)
                      if self.stack_mh and self.mh_alts and s.range_trusted else None)
            kw = {}
            if self.map_states:
                self._cb_enable(eskf)
                kw["bias"] = [(self._map_key((g,)), self._msq_map, True)]
            res = eskf.update_landmark_body(pb, self.P_L[g], f * V, cap_us=cap_us,
                                            att_gain_scale=(self.att_couple if s.range_trusted or self.bearing_att_couple is None
                                                            else self.bearing_att_couple), **kw)
            if self.map_states:
                self._map_rec(rec, eskf, (g,))
            if mh_pre is not None:
                self._mh_after(mh_pre, bool(res.accepted))
            rec["accepted"] = bool(res.accepted)
            rec["nis_f"] = np.nan if res.nis is None else float(res.nis)
            if res.innov is not None:
                rec["r_n"], rec["r_e"], rec["r_d"] = eskf.R @ np.asarray(res.innov, float)
            if not res.accepted:
                continue
            rec["inflate"], rec["dp"], rec["dth_deg"] = float(res.inflated), float(res.dp_norm), math.degrees(float(res.dtheta_norm))
            self.hist[g].append(cap_s)
            self.n_accepted += 1
            self.n_bearing += int(not s.range_trusted)
            self.t_last_accepted = cap_s
            sig_n, sig_ang = self.noise.normal_sigma_of(s)
            if s.normal_body is not None and sig_n is not None \
                    and s.range_trusted:
                # BEARING-ONLY SIGHTINGS NEVER WRITE ATTITUDE (the `s.range_trusted`
                # term above). A sighting whose RANGE the detector refused to trust is a
                # sighting whose POSE it refused to trust -- they come from the same
                # solve, and under DET_V2_LOCALIZE_FILTER a demoted v2 sighting has had
                # its normal cleared outright. Before 2026-09-20 they wrote one anyway:
                # 100 % of accepted rows carried a finite normal in 0122 (761/761) and
                # 0123 (1352/1352), and 390 of 0122's were status='bearing',
                # method='v2+corners+mixed' -- sightings whose range the detector refused
                # and whose attitude was fused at normal_sigma_deg 5 deg regardless.
                #
                # What it cost, measured against the VISION-INDEPENDENT FC filter over
                # the whole armed window of all seven 2026-09-19 runs: mean |dpitch|
                # 1.48-4.28 deg in EVERY run (peaks 2.9-15.4) while mean |droll| stayed
                # under 0.35 deg. A race gate's normal is near-horizontal, so it levers
                # PITCH and not roll -- the corrupted axis is exactly the one this path
                # can corrupt -- and the divergence BUILDS over seconds at a flat fix
                # rate, which is a cumulative bias, not a per-fix spike. A pitch error
                # feeds the ESKF's vertical channel directly, and the vertical channel is
                # what aborted three of the seven takeoffs. board_vs_checkout.md 2.3, H3.
                #
                # De-rotation on the MAIN path (MonoRace Fig. 7b, 2512.20475 VI.C.3):
                # a single gate's PnP attitude is unusable past ~5 m, so past
                # `normal_max_range_m` the normal is not fused as attitude at all --
                # the filter's own is better, and the normal has already done its
                # work as the 4th DOF of the association score above. Unlike the
                # recovery path (see implied_pose), here the filter IS tracking, so
                # its attitude really is the better of the two.
                # THE TWO-GATE ESCAPE HATCH DOES NOT APPLY TO A v2 SIGHTING (2026-09-20,
                # user's decision: "don't worry about putting anything more than the bearing
                # when a gate is too far"). `n_ranged >= 2` is a fact about the FRAME, not
                # about the fit -- two ranged gates pin the heading through their POSITIONS,
                # in update_landmark_body, which has already run by here; this branch hands
                # eskf15.update_normal_body ONE sighting's normal at a flat normal_sigma_deg,
                # and a second gate elsewhere in the image does not make it any better.
                #
                # It became load-bearing when the segmenter's strong-component restore began
                # ranging gates 2 and 3 from the pad: the count then fires on 1774 pad frames
                # instead of 261, and 539 far normals -- 68-74 px gates at 68 deg of
                # obliquity, where yaw is barely observable -- would be fused as if they were
                # good to 5 deg. Past `normal_max_range_m` a far v2 gate now contributes its
                # RANGE and its BEARING and nothing else; its heading still goes in through
                # update_yaw below, and the normal still scores the association as the 4th
                # DOF regardless of any of this.
                #
                # CLASSICAL-ORIGIN SIGHTINGS ARE UNTOUCHED, including the ones V1pV2
                # carries in v1's list: the key is the SIGHTING's own method, not the mode the
                # board is flying, and the classical path is the one that flies today. An
                # earlier attempt to gate both paths on a per-fit yaw-resolution bound was
                # measured against the FC and made 0125 and 0130 worse, so it is not here.
                _far_v2 = (self.normal_max_range_m > 0.0
                           and s.range_m > self.normal_max_range_m
                           and str(getattr(s, "method", "")).startswith("v2"))
                if not _far_v2 and (self.normal_max_range_m <= 0.0
                                    or s.range_m <= self.normal_max_range_m or n_ranged >= 2):
                    rn = eskf.update_normal_body(s.normal_body, self.axes[g],
                                                 math.sqrt(f) * sig_n, cap_us=cap_us)
                else:
                    # a far, lone normal: its heading only (MonoRace's rule), so a
                    # noisy distant fit cannot lever roll/pitch, which the FC now holds
                    n_w = eskf.R @ s.normal_body
                    ax = self.axes[g] * (1.0 if float(n_w @ self.axes[g]) >= 0.0 else -1.0)
                    dpsi = wrap(math.atan2(ax[1], ax[0]) - math.atan2(n_w[1], n_w[0]))
                    rn = eskf.update_yaw(eskf.euler()[2] + dpsi,
                                         math.sqrt(f) * sig_ang, cap_us=cap_us)
                rec["normal_ok"] = bool(rn is not None and rn.accepted)
        if pscored:
            full_gates = {d["rec"]["gate_id"] for d in matched if d["rec"]["status"] == "matched"}
            self._fuse_partials(pscored, eskf, cap_s, cap_us, full_gates)
        return FrameResult(records, False, hit, cap_us)

    # ------------------------------------------------------------ partial sightings (MapFusion(partial=True))
    def _cb_enable(self, eskf):
        """eskf's ColoredBias states, on with this fusion's settings (the partial rows' tau, else MAP_STATE_TAU; the constant pool
        sized for every map track under map_states; eskf15's default max_slots otherwise)."""
        tau = self.partial_corr_tau_s if self.partial_corr_tau_s > 0.0 else MAP_STATE_TAU
        return eskf.enable_colored_bias(tau, max_slots=self._cb_slots, consider=self.partial_corr_consider)

    def _map_key(self, gs):
        """map_states: the ColoredBias key of the map-error state of openings gs (the partial rows' map slot key)"""
        return ("map",) + self._track(gs)

    def _map_rec(self, rec, eskf, gs):
        """map_states: the record's mo_n/e/d, the world offset b = Sw u of gs's map-error state after this fix (none: no slot)."""
        cb = eskf.cb
        i = None if cb is None else cb.slot(self._map_key(gs))
        if i is None:
            return
        u = cb.u[3 * i:3 * i + 3]
        rec["mo_n"], rec["mo_e"], rec["mo_d"] = (self._map_hv[0] * float(u[0]), self._map_hv[0] * float(u[1]),
                                                  self._map_hv[1] * float(u[2]))

    def map_offsets(self, eskf):
        """map_states: {opening label: world (n, e, d) offset of its map-error state} for the openings that have one."""
        out = {}
        cb = eskf.cb
        if not self.map_states or cb is None:
            return out
        for g, lab in enumerate(self.labels):
            i = cb.slot(self._map_key((g,)))
            if i is not None:
                u = cb.u[3 * i:3 * i + 3]
                out[lab] = np.array([self._map_hv[0] * u[0], self._map_hv[0] * u[1], self._map_hv[1] * u[2]])
        return out

    def _partial_R(self, s):
        k = s.partial.k
        if self._mcb_part is not None:                  # map_sigma_hv: the map's measured (h, h, v) in this row's subspace
            U = s.partial.U
            return s.partial.R + np.eye(k) * self.partial_floor_m ** 2 + U.T @ self._mcb_part @ U
        return s.partial.R + np.eye(k) * (self.partial_floor_m ** 2 + self.partial_map_sigma ** 2)

    def _corr_on(self):
        return self.partial_corr_tau_s > 0.0

    def _partial_Rw_Hb(self, s):
        """partial_corr: (the white part of the row's covariance, Hb = sqrtm((1 - eta) Rn) U^T, Hm) -- see __init__. Hm: the
        map error's own map (k x 3, partial_corr_map "bias"), else None; the white part's map term by partial_corr_map."""
        k = s.partial.k
        Rn = 0.5 * (s.partial.R + s.partial.R.T) + np.eye(k) * self.partial_floor_m ** 2
        w, Q = np.linalg.eigh(Rn)
        U = np.asarray(s.partial.U, float)
        Hb = (Q * np.sqrt(np.maximum(w, 0.0) * (1.0 - self.partial_corr_eta))) @ Q.T @ U.T
        if self.partial_corr_map == "bias":
            return self.partial_corr_eta * Rn, Hb, U.T @ self._msq_part
        if self.partial_corr_map == "white" and self._mcb_part is not None:
            return self.partial_corr_eta * Rn + U.T @ self._mcb_part @ U, Hb, None
        return self.partial_corr_eta * Rn + np.eye(k) * self.partial_map_sigma ** 2, Hb, None

    def _row_bias(self, gs, Hb, Hm):
        """the bias argument of a row fused to openings gs: its track's OU slot, and with Hm its opening's constant map slot"""
        t = self._track(gs)
        if Hm is None:
            return (t, Hb)
        return [(t, Hb, False), (("map",) + t, Hm, True)]

    @staticmethod
    def _row_prior(Hb, Hm):
        """the row's bias part with every slot at its prior (u = 0, cov I, uncorrelated)"""
        return Hb @ Hb.T if Hm is None else Hb @ Hb.T + Hm @ Hm.T

    def _track(self, gs):
        """partial_corr: the track of a row fused to openings gs -- its stack (either member or the mixture), else the opening"""
        for st in self.stacks:
            if any(g in st for g in gs):
                return ("stack",) + tuple(st)
        return ("gate", int(gs[0]))

    def _partial_nis(self, s, eskf, R, p_L=None, alias_p_L=None, gs=None, Hb=None, Hm=None):
        bias = None
        if Hb is not None and getattr(eskf, "cb", None) is not None:
            bias = self._row_bias(gs, Hb, Hm)
        elif Hb is not None:
            R = R + self._row_prior(Hb, Hm)                         # no bias states yet: every track at its prior
        _, r, S, _ = eskf.landmark_partial(s.pos_body, s.partial.U, R, p_L, alias_p_L=alias_p_L, bias=bias)
        try:
            return float(r @ np.linalg.solve(S, r))
        except np.linalg.LinAlgError:
            return math.inf

    def _stack_axis(self, gs):
        """unit world axis between the members of a stack (gs: its two opening indices)"""
        a = self.P_L[gs[0]] - self.P_L[gs[-1]]
        return a / max(float(np.linalg.norm(a)), 1e-12)

    # ------------------------------------------------------------ two-hypothesis stack (stack_mh) and reacquire
    def _stack_partner(self, g):
        for st in self.stacks:
            if g in st:
                return st[0] if st[1] == g else st[1]
        return None

    def _mh_ll(self, eskf, pos_body, U, Rk, g, dxp=None, member=None):
        """(log-likelihood, NIS, k) of a ranged sighting against opening g for the component offset dxp (world position;
        None: the dominant). An image-named member of g's stack adds log(1 - mh_eps) when g is it, log(mh_eps) when g
        is its partner."""
        _, r, S, _ = eskf.landmark_partial(pos_body, U, Rk, self.P_L[g])
        if dxp is not None:
            r = r + U.T @ (eskf.R.T @ dxp)                 # h(p + dp) = h(p) - R^T dp
        try:
            nis = float(r @ np.linalg.solve(S, r))
            _, logdet = np.linalg.slogdet(2.0 * math.pi * S)
        except np.linalg.LinAlgError:
            return -math.inf, math.inf, U.shape[1]
        ll = -0.5 * nis - 0.5 * float(logdet)
        if member is not None and member in self.labels:
            gm = self.labels.index(member)
            if self._stack_partner(gm) is not None and (g == gm or self._stack_partner(gm) == g):
                ll += math.log(1.0 - self.mh_eps) if g == gm else math.log(self.mh_eps)
        return ll, nis, U.shape[1]

    def _mh_member_ll(self, s, eskf, R, g, dxp=None):
        return self._mh_ll(eskf, s.pos_body, s.partial.U, R, g, dxp, s.partial.member)[0]

    def _mh_items(self, usable, partials):
        """The frame's ranged, non-alias sightings as (pos_body, U, R, k, member): the evidence for the weights and for
        re-acquisition. Aliases carry no member information (their prediction is the same under both members)."""
        items = []
        for s, _ in usable:
            if s.range_trusted and np.all(np.isfinite(s.pos_body)):
                r_cam, u = self._ray(s)
                items.append(dict(pos_body=s.pos_body, U=np.eye(3), R=self.noise.V(s, r=r_cam, u=u, map_cov_body=self._mcb_noise), k=3, member=None))
        for s, _ in partials:
            if not s.partial.alias:
                items.append(dict(pos_body=s.pos_body, U=s.partial.U, R=self._partial_R(s), k=s.partial.k,
                                  member=s.partial.member))
        return items

    def _mh_loglik(self, items, eskf, dxp):
        """A component's predictive log-likelihood of the frame: each item against its best opening under the component;
        outside the component's chi2_k 99 % gate the item is clutter (capped at the gate, plus log mh_beta)."""
        tot = 0.0
        for it in items:
            if it.get("skip"):
                continue
            best = self._mh_best(it, eskf, dxp)
            if best is None or not np.isfinite(best[0]):
                continue
            ll, nis, k = best[:3]
            G = chi2(0.99, k)
            if nis > G:
                ll = ll + 0.5 * nis - 0.5 * G + math.log(self.mh_beta)
            tot += ll
        return tot

    def _mh_best(self, it, eskf, dxp):
        best = None
        for g in range(len(self.gates)):
            ll, nis, k = self._mh_ll(eskf, it["pos_body"], it["U"], it["R"], g, dxp, it["member"])
            if best is None or ll > best[0]:
                best = (ll, nis, k, g)
        return best

    def _mh_symmetric(self, it, eskf):
        """mh_v2: an unnamed sighting that every component puts, inside its own chi2_k 99 % gate, on a member of one
        and the same stack."""
        if it["member"] is not None:
            return False
        stack = None
        for dxp in [None] + [a["dx"][0:3] for a in self.mh_alts]:
            b = self._mh_best(it, eskf, dxp)
            if b is None or not np.isfinite(b[0]) or b[1] > chi2(0.99, b[2]):
                return False
            st = next((tuple(x) for x in self.stacks if b[3] in x), None)
            if st is None or (stack is not None and st != stack):
                return False
            stack = st
        return True

    def _mh_normalize(self):
        lw = np.array([self.mh_lw0] + [a["logw"] for a in self.mh_alts])
        m = float(lw.max())
        z = m + math.log(float(np.exp(lw - m).sum()))
        self.mh_lw0 -= z
        for a in self.mh_alts:
            a["logw"] -= z

    def _mh_pre(self, usable, partials, eskf, cap_s, records):
        if self.mh_t is not None and cap_s > self.mh_t:
            dt = cap_s - self.mh_t
            for a in self.mh_alts:
                a["dx"][0:3] = a["dx"][0:3] + a["dx"][3:6] * dt
        if self.mh_t is None or cap_s > self.mh_t:
            self.mh_t = cap_s
        items = self._mh_items(usable, partials)
        if self.stack_mh and self.mh_alts and items:
            if self.mh_v2:
                for it in items:
                    it["skip"] = self._mh_symmetric(it, eskf)
            self.mh_lw0 += self._mh_loglik(items, eskf, None)
            for a in self.mh_alts:
                a["logw"] += self._mh_loglik(items, eskf, a["dx"][0:3])
            self._mh_normalize()
            self._mh_resolve(eskf, cap_s)
        if self.reacquire and items:
            self._reacq_check(items, eskf, cap_s)
        if self.stack_mh:
            w = max((math.exp(a["logw"]) for a in self.mh_alts), default=0.0)
            for rec in records:
                rec["mh_n"], rec["mh_w_alt"] = 1 + len(self.mh_alts), w

    def _mh_resolve(self, eskf, cap_s):
        if self.mh_alts:
            j = int(np.argmax([a["logw"] for a in self.mh_alts]))
            if math.exp(self.mh_alts[j]["logw"]) > self.mh_switch:
                dx = self.mh_alts[j]["dx"].copy()
                eskf.reanchor(p=np.asarray(eskf.p, float) + dx[0:3], v=np.asarray(eskf.v, float) + dx[3:6],
                              why="stack_mh: the alternative member's component is the dominant")
                old = dict(dx=-dx, logw=self.mh_lw0)
                self.mh_lw0 = self.mh_alts[j]["logw"]
                self.mh_alts = [old] + [dict(dx=a["dx"] - dx, logw=a["logw"]) for i, a in enumerate(self.mh_alts) if i != j]
                self.n_mh_switch += 1
                self.mh_log.append(dict(t=cap_s, kind="switch", dp=dx[0:3].tolist(), w=math.exp(self.mh_lw0)))
        # merge (Salmond 1990): an alternative within 0.5 m of the dominant is the same hypothesis by now; its weight joins
        # the dominant's
        merged = [a for a in self.mh_alts if float(np.linalg.norm(a["dx"][0:3])) < 0.5]
        if merged:
            lw = [self.mh_lw0] + [a["logw"] for a in merged]
            m = max(lw)
            self.mh_lw0 = m + math.log(sum(math.exp(x - m) for x in lw))
            self.mh_alts = [a for a in self.mh_alts if float(np.linalg.norm(a["dx"][0:3])) >= 0.5]
            self.mh_log.append(dict(t=cap_s, kind="merge", n=len(merged)))
        kept = [a for a in self.mh_alts if math.exp(a["logw"]) >= self.mh_prune]
        if len(kept) < len(self.mh_alts):
            self.n_mh_prune += len(self.mh_alts) - len(kept)
            self.mh_log.append(dict(t=cap_s, kind="collapse", n=len(self.mh_alts) - len(kept)))
            self.mh_alts = kept
            self._mh_normalize()

    def _mh_before(self, eskf, pos_body, U, Rk, gs, member, spawn=None):
        """Before the dominant fuses one sighting: its residual and gain, and each alternative's own residual (its own
        member for a stack fix, its own mean) and gate verdict; and, for a split, the other member's."""
        alias = self.P_L[list(gs)] if len(gs) > 1 else None
        p_L = None if alias is not None else self.P_L[gs[0]]
        Hk, r_dom, S, _ = eskf.landmark_partial(pos_body, U, Rk, p_L, alias_p_L=alias)
        K = np.asarray(eskf.P, float)[0:6, :] @ Hk.T @ np.linalg.inv(S)
        if alias is not None and self.alias_consider:
            a = self._stack_axis(gs)                     # the same Schmidt gain the filter applies (zero along the axis)
            Pa = np.eye(3) - np.outer(a, a)
            K = np.vstack([Pa @ K[0:3], Pa @ K[3:6]])
        k = U.shape[1]
        G = chi2(0.99, k)
        RwT = eskf.R.T

        def resid(g, dxp):
            if g is None:
                _, r, S2, _ = eskf.landmark_partial(pos_body, U, Rk, None, alias_p_L=alias)
            else:
                _, r, S2, _ = eskf.landmark_partial(pos_body, U, Rk, self.P_L[g])
            if dxp is not None:
                r = r + U.T @ (RwT @ dxp)
            return r, float(r @ np.linalg.solve(S2, r)) <= G

        partner = self._stack_partner(gs[0]) if alias is None else None
        alts = []
        for a in self.mh_alts:
            g_a = None if alias is not None else gs[0]
            if partner is not None:
                ll = {g: self._mh_ll(eskf, pos_body, U, Rk, g, a["dx"][0:3], member)[0] for g in (gs[0], partner)}
                g_a = max(ll, key=ll.get)
            r_a, acc_a = resid(g_a, a["dx"][0:3])
            alts.append((a, r_a, acc_a))
        new = None
        informative = False
        if spawn is not None and spawn[0] is not None:
            # only a sighting that sees along the stack axis can tell the members apart (|U^T R^T a| >= 0.5): a k = 1/2
            # partial across it would spawn a copy of the dominant that no later evidence could separate
            ax = self.P_L[spawn[0]] - self.P_L[gs[0]]
            ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
            informative = float(np.linalg.norm(U.T @ (RwT @ ax))) >= 0.5
        if informative and not self.mh_alts and math.exp(spawn[1]) >= self.mh_prune:
            r_o, acc_o = resid(spawn[0], None)
            new = (r_o, acc_o, float(spawn[1]), spawn[0])
        return dict(K=K, r_dom=r_dom, alts=alts, new=new)

    def _mh_after(self, pre, acc_dom, cap_s=None):
        """After the dominant's update: every alternative moves by the shared gain, dx += K (r_alt - r_dom), each term
        counted only where that component's own gate accepted it (the exact linear Gaussian-sum update)."""
        K, r_dom = pre["K"], pre["r_dom"]
        base = r_dom if acc_dom else np.zeros_like(r_dom)
        for a, r_a, acc_a in pre["alts"]:
            a["dx"] = a["dx"] + K @ ((r_a if acc_a else np.zeros_like(r_a)) - base)
        if pre["new"] is not None:
            r_o, acc_o, lo, g_o = pre["new"]
            take = acc_o or self.mh_v2                       # mh_v2: the alternative is defined by this sighting
            self.mh_alts.append(dict(dx=K @ ((r_o if take else np.zeros_like(r_o)) - base), logw=self.mh_lw0 + lo))
            self._mh_normalize()
            self.n_mh_split += 1
            self.mh_log.append(dict(t=self.mh_t, kind="split", other=self.labels[g_o], odds=math.exp(lo),
                                    dp=self.mh_alts[-1]["dx"][0:3].tolist()))

    def _reacq_check(self, items, eskf, cap_s):
        """Re-acquisition: this frame's REFUSED ranged k = 3 fixes (best opening outside chi2_3 99 %), with the last
        reacq_window_s of refused ones carried forward by the corrections applied since; >= reacq_min of them from >= 2
        frames that agree with each other while their consensus fails the filter's own gate widen P_pp along it."""
        G3 = chi2(0.99, 3)
        Rw = eskf.R
        now = []
        for it in items:
            if it["k"] != 3:
                continue
            best = None
            for g in range(len(self.gates)):
                _, r, S, V = eskf.landmark_partial(it["pos_body"], it["U"], it["R"], self.P_L[g])
                try:
                    nis = float(r @ np.linalg.solve(S, r))
                except np.linalg.LinAlgError:
                    continue
                if best is None or nis < best[0]:
                    best = (nis, g, r, V)
            if best is None or best[0] <= G3:
                continue
            U = it["U"]
            now.append(dict(t=cap_s, delta=-(Rw @ (U @ best[2])), W=Rw @ (U @ best[3] @ U.T) @ Rw.T,
                            corr=self.reacq_corr.copy(), gate=best[1]))
        while self.reacq_buf and cap_s - self.reacq_buf[0]["t"] > self.reacq_window_s:
            self.reacq_buf.popleft()
        if not now:
            return
        pool = (list(self.reacq_buf) + now)[-6:]            # chi2 table to 16 dof: at most 6 fixes (15)
        if len(pool) >= self.reacq_min and len({it["t"] for it in pool}) >= 2:
            ds, Wi = [], []
            for it in pool:
                ds.append(it["delta"] - (self.reacq_corr - it["corr"]))
                age = max(cap_s - it["t"], 0.0)
                Wi.append(np.linalg.inv(it["W"] + np.eye(3) * ((self.reacq_drift_mps * age) ** 2 + 1e-6)))
            A = sum(Wi)
            dbar = np.linalg.solve(A, sum(w @ d for w, d in zip(Wi, ds)))
            chi = sum(float((d - dbar) @ w @ (d - dbar)) for w, d in zip(Wi, ds))
            P = np.asarray(eskf.P, float)
            if chi <= chi2(0.99, 3 * (len(pool) - 1)) and float(dbar @ np.linalg.solve(P[0:3, 0:3], dbar)) > G3:
                P2 = P.copy()
                P2[0:3, 0:3] += np.outer(dbar, dbar) + np.eye(3) * self.reacq_floor_m ** 2
                eskf.P = 0.5 * (P2 + P2.T)
                self.n_reacq += 1
                self.mh_log.append(dict(t=cap_s, kind="reacquire", n=len(pool), dp=dbar.tolist(), chi=chi))
                self.reacq_buf.clear()
                return
        self.reacq_buf.extend(now)

    def _score_partials(self, partials, eskf):
        """Association of each partial sighting, on the frame's pre-fusion state: its k-dof NIS against every opening and
        against each stack as a mixture (eskf.landmark_partial with alias_p_L). The candidates are the openings (a stack's
        members only when the publisher did not flag the alias) and, for a flagged alias, the stack mixtures. The best
        must pass chi2(assoc_conf, k) and beat the next candidate by assoc_margin; when the best two are the members of
        one stack within stack_margin, the stack's mixture replaces them (no member is chosen). Returns the matched."""
        out = []
        in_stack = {i for st in self.stacks for i in st}
        for s, rec in partials:
            P = s.partial
            k, R = P.k, self._partial_R(s)
            Hb = Hm = None
            if self._corr_on():
                R, Hb, Hm = self._partial_Rw_Hb(s)
            # an image-named stack member excludes its stack partner (and the mixture) from the candidates; under
            # stack_mh the name is a likelihood instead (below), never a hard rule
            gm = (self.labels.index(P.member) if P.member is not None and P.member in self.labels and not self.stack_mh
                  else None)
            excl = {i for st in self.stacks if gm in st for i in st if i != gm} if gm is not None else set()
            cands = [(self._partial_nis(s, eskf, R, self.P_L[g], gs=(g,), Hb=Hb, Hm=Hm), (g,)) for g in range(len(self.gates))
                     if not (P.alias and g in in_stack) and g not in excl]
            if self.stack_kind_assoc:
                gn = self.labels.index(P.member) if P.member is not None and P.member in self.labels else None
                if P.alias:
                    cands = []                                   # the stack mixtures only (below)
                elif gn is not None and self._stack_partner(gn) is not None:
                    allowed = {gn} if not self.stack_mh else {i for st in self.stacks if gn in st for i in st}
                    cands = [c for c in cands if c[1][0] in allowed]
            mix = {st: self._partial_nis(s, eskf, R, alias_p_L=self.P_L[list(st)], gs=st, Hb=Hb, Hm=Hm) for st in self.stacks}
            if P.alias:
                cands += [(v, st) for st, v in mix.items()]
            cands = sorted((c for c in cands if np.isfinite(c[0])), key=lambda c: c[0])
            if not cands:
                rec["status"] = "no_match"
                continue
            best, rest = cands[0], cands[1:]
            mh_other = mh_lo = None
            partner = self._stack_partner(best[1][0]) if (not P.alias and len(best[1]) == 1) else None
            if partner is not None and self.stack_mh:
                # two hypotheses: the dominant takes the member with the higher posterior (state + image), the other
                # becomes an alternative component in _fuse_partials when its odds are >= mh_prune
                ll = {g: self._mh_member_ll(s, eskf, R, g) for g in (best[1][0], partner)}
                g_dom = max(ll, key=ll.get)
                mh_other = partner if g_dom == best[1][0] else best[1][0]
                mh_lo = ll[mh_other] - ll[g_dom]
                best = (self._partial_nis(s, eskf, R, self.P_L[g_dom]), (g_dom,))
                rest = [c for c in rest if c[1] != (mh_other,) and c[1][0] != g_dom]
            elif partner is not None and self.stack_margin <= 0.0:
                rest = [c for c in rest if c[1] != (partner,)]   # association by state: the nearer member, no tie-break
            if (not P.alias and gm is None and not self.stack_mh and rest and len(best[1]) == 1 and len(rest[0][1]) == 1
                    and tuple(sorted((best[1][0], rest[0][1][0]))) in mix
                    and rest[0][0] - best[0] < self.stack_margin):
                st = tuple(sorted((best[1][0], rest[0][1][0])))
                best = (mix[st], st)
                rest = [c for c in rest if c[1][0] not in st]
            g0 = best[1][0] if len(best[1]) == 1 else min(best[1], key=lambda g: self._partial_nis(s, eskf, R, self.P_L[g], gs=(g,), Hb=Hb, Hm=Hm))
            rec.update(nis=float(best[0]), nis2=float(rest[0][0]) if rest else np.nan, gate=self.labels[g0], gate_id=g0)
            if best[0] > chi2(self.assoc_conf, k):
                rec["status"] = "no_match"
                continue
            if rest and rest[0][0] - best[0] < self.assoc_margin:
                rec["status"] = "ambiguous"
                continue
            rec["status"] = "matched"
            out.append(dict(s=s, rec=rec, gates=best[1], nis=float(best[0]), k=k, R=R, Hb=Hb, Hm=Hm, mh_other=mh_other, mh_lo=mh_lo))
        return out

    def _fuse_partials(self, pscored, eskf, cap_s, cap_us, full_gates):
        """One sighting per opening: a full ranged sighting of it in this frame wins, then the larger k, then the lower NIS
        per dof. Each survivor is fused by eskf.update_landmark_body_partial, tau_c de-weighted as the full fixes are."""
        pscored.sort(key=lambda d: (-d["k"], d["nis"] / d["k"]))
        seen = set(full_gates)
        for d in pscored:
            s, rec, gs = d["s"], d["rec"], d["gates"]
            if any(g in seen for g in gs):
                rec["status"] = "duplicate"
                continue
            seen.update(gs)
            self.n_partial += 1
            f = max(self._deweight(g, cap_s) for g in gs) * self._partial_ou(gs, cap_s)
            rec["deweight"] = f
            U = s.partial.U
            Hb = d.get("Hb")
            bias = None
            if Hb is not None:
                self._cb_enable(eskf)
                bias = self._row_bias(gs, Hb, d.get("Hm"))
                Rm = f * d["R"] + self._row_prior(Hb, d.get("Hm"))       # the row's marginal covariance (logged)
            else:
                Rm = f * d["R"]
            Vw = eskf.R @ (U @ Rm @ U.T) @ eskf.R.T
            rec["v_nn"], rec["v_ne"], rec["v_nd"], rec["v_ee"], rec["v_ed"], rec["v_dd"] = \
                Vw[0, 0], Vw[0, 1], Vw[0, 2], Vw[1, 1], Vw[1, 2], Vw[2, 2]
            alias = self.P_L[list(gs)] if len(gs) > 1 else None
            mh_pre = None
            if self.stack_mh and (self.mh_alts or d.get("mh_other") is not None):
                mh_pre = self._mh_before(eskf, s.pos_body, U, f * d["R"], gs, s.partial.member,
                                         spawn=(d.get("mh_other"), d.get("mh_lo")))
            if alias is not None and self.alias_consider:
                res = eskf.update_landmark_body_partial(s.pos_body, U, f * d["R"], None, cap_us=cap_us,
                                                        att_gain_scale=self.att_couple, alias_p_L=alias,
                                                        consider_axis=self._stack_axis(gs), bias=bias)
            else:
                res = eskf.update_landmark_body_partial(s.pos_body, U, f * d["R"], None if alias is not None else self.P_L[gs[0]],
                                                        cap_us=cap_us, att_gain_scale=self.att_couple, alias_p_L=alias, bias=bias)
            if mh_pre is not None:
                self._mh_after(mh_pre, bool(res.accepted))
            if self.map_states:
                self._map_rec(rec, eskf, gs)
            rec["accepted"] = bool(res.accepted)
            rec["nis_f"] = np.nan if res.nis is None else float(res.nis)
            if res.innov is not None:
                rec["r_n"], rec["r_e"], rec["r_d"] = eskf.R @ (U @ np.asarray(res.innov, float))
            if not res.accepted:
                continue
            rec["inflate"], rec["dp"], rec["dth_deg"] = float(res.inflated), float(res.dp_norm), math.degrees(float(res.dtheta_norm))
            if self.partial_tau_s > 0.0:
                self.part_last[tuple(gs)] = cap_s
            for g in gs:
                self.hist[g].append(cap_s)
            self.n_accepted += 1
            self.n_partial_accepted += 1
            self.t_last_accepted = cap_s
