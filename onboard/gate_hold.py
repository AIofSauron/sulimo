#!/usr/bin/env python3
"""Gate hold: hover a fixed distance in front of one gate on the PnP (METHOD 6.6).

A pure module, no I/O, no phases, no arming, like hover_controller.py.
`start_sequence.py --law hover --gate-hold-m 5` runs it as a GATE_HOLD phase
after the hover. Three pieces, in the order a sighting travels:

  GateMeasurement   one camera frame -> one Sighting in the body frame, or the
                    reason there is none. A thin adapter over gate_detector:
                    the largest red blob, the OUTER 2.72 m square when the ring
                    is whole (the regime the walkabout audit validated) else the
                    1.5 m OPENING when it is clipped but enclosed, through
                    `estimate_pose_solvepnp` with the matching size; else, under
                    ~2.4 m where the opening itself runs off the frame, the
                    PARTIAL fit (METHOD 6.6 item 3): the opening's edges as
                    lines -- the two members, and the top or bottom edge when
                    in frame -- each the plane through the optical centre. With
                    a horizontal edge that is a complete position and normal
                    (the members' vanishing direction is the world vertical);
                    with the members alone it is two planes for the anchor to
                    complete. It trusts
                    the fit on its own terms -- reprojection error, range window,
                    a normal that is horizontal once the attitude is taken out --
                    and never through observe()'s `range_trusted`, which marks the
                    opening fit untrusted for the simulator's field of view, nor
                    through DET_PRIOR's chamfer path, which would pre-empt it.
  GateAnchor        the first K consistent sightings after engage set the gate's
                    world pose from the estimator's own state (p_L = p + R p_body,
                    n_L = the horizontal part of R n_body) and LATCH it for the
                    flight. Absolute accuracy is irrelevant: a hold only needs
                    the landmark to stop moving. Every later sighting is fused
                    against it with ESKF15.update_landmark_body and
                    update_normal_body at its capture epoch (the filter rewinds
                    and replays its IMU buffer), with the anisotropic noise of
                    METHOD 4.3 sized from the audit (1 % of range along the ray,
                    2 % across it; GateAnchor), and with the landmark
                    residual ALLOWED TO CORRECT ATTITUDE (att_gain_scale 1.0,
                    overriding eskf15's racing-era LM_ATT_COUPLE = 0): a fixed
                    landmark watched from a hover is the levelling reference the
                    filter has no other way to get in flight. Measured on the toy
                    (test_gate_hold.py): with the coupling the hold is within
                    5 cm for a seed tilt error up to 7 deg; without it 1 deg
                    costs 0.3 m, 3 deg 0.8 m, 5 deg diverges. Staleness: no accepted
                    sighting for `stale_s` -> the hold drops to velocity damping
                    (stop chasing a drifting position); `lost_s` -> land.
  GateHold          the law: an approach along a straight line from the hover
                    point to p_ref = p_L + d n_L at <= `approach_mps`, then the
                    hold, all through an unchanged hover_controller.HoverController
                    -- position -> attitude -> damped body rates -> sticks through
                    the FC's rate curve, altitude -> throttle. Yaw reference: the
                    nose at the gate. Height reference: the opening centre.
                    Then, asked for (`begin_transit`, once the hold has settled),
                    the TRANSIT through the opening to an exit point behind it,
                    the TURN in place and the REHOVER at a point given relative
                    to the gate -- the same law, its reference on straight-line
                    slews from the latched landmark, dead-reckoning while the
                    gate is out of frame (the anchor's blind budget) and on
                    vision again once the turn brings it back.

Frames: world NED, body FRD (METHOD 3.4). The PnP normal points TOWARD the camera
(gate_detector.estimate_pose_solvepnp), so the hold point is p_L + d n_L and the
heading that faces the gate is atan2(-n_E, -n_N).

    meas = GateMeasurement(hold_m=5.0)                  # needs cv2 + gate_detector
    s = meas.measure(img_bgr, roll, pitch, t_capture)   # Sighting (accepted or not)
    hold = GateHold(HoverGains(hover_throttle=0.38), curves, stick_signs, GateAnchor(5.0))
    hold.engage(p, yaw, z_up)                            # at the hover point
    hold.sighting(s, eskf, t_now)                        # under the estimator's lock
    out = hold.step(dt, t_now, p, v, roll, pitch, yaw, w_body, z_up, vz_up)
    roll_stick, pitch_stick, yaw_stick = out["sticks"]; throttle = out["throttle"]
    if out["land"]: ...                                  # the anchor gave up

`test_gate_hold.py` closes the loop on the toy quad with a real ESKF15 and a
simulated PnP camera (30 Hz, 100 ms late, dropouts, flipped normals).
"""
import math
import os

import numpy as np

import params

G = 9.80665

# --gate-detector (start_sequence.py), reaching the detector's worker as
# GATE_DETECTOR_MODE: which of the two gate paths runs on a frame, and in which
# order (start_sequence's --gate-detector choices spell the same five out,
# plus the aliases below).
# 'classical' is the default and v1 alone; every other mode needs
# DET_CORNERS_V2 (start_sequence sets it), and where both run they run on the
# SAME frame, the second only when the first has no accepted sighting.
# Declared ONCE in aigp.registry (stdlib only, so this module's lazy import of gate_detector is
# kept); gate_detector and seqlib.args read the same tuple (onboard/test_detector_names.py).
from aigp.registry import DETECTOR_MODE_NAMES as GATE_DETECTOR_MODES   # noqa: E402

# Old spellings still accepted, restated here for the same reason the tuple is:
# gate_detector is imported lazily.  `V1pV2` was `hybrid-merge` until 2026-09-20.
# These must not drift from gate_detector.GATE_DETECTOR_MODE_ALIASES --
# test_gate_detector_v2_path asserts the two resolvers agree on every input.
from aigp.registry import DETECTOR_MODE_ALIASES as GATE_DETECTOR_MODE_ALIASES   # noqa: E402


def resolve_mode(name):
    """The canonical GATE_DETECTOR_MODES spelling of `name`, or None when it names
    no mode (gate_detector.resolve_mode restated, not imported)."""
    m = (name or "").strip()
    m = GATE_DETECTOR_MODE_ALIASES.get(m, m)
    return m if m in GATE_DETECTOR_MODES else None


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def wrap_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rot_level(roll, pitch):
    """Body (FRD) -> yaw-free world: R_y(pitch) R_x(roll), aerospace ZYX without the yaw."""
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return ry @ rx


def rot_ned(roll, pitch, yaw):
    """Body (FRD) -> world NED: R_z(yaw) R_y(pitch) R_x(roll)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ rot_level(roll, pitch)


# ============================================================ sighting ====
class Sighting:
    """One fit of the gate, in the body frame, at capture time `t_cap` (s, the
    estimator's monotonic clock). `accepted` says the measurement adapter trusts it;
    `reason` says why not. `method` is 'outer' (2.72 m border), 'inner' (1.5 m
    opening) or 'partial' (the opening's edges as lines, METHOD 6.6 item 3), or
    v2's own 'v2+...' where the corner-centric path produced it (nothing else
    starts with 'v2': pad_candidate reads that prefix). `stage` names the
    --gate-detector stages that ran on the frame, the last of which produced
    this sighting: 'classical', 'v2', 'v2->classical' or 'v1->v2'.
    `normal_body` points toward the camera.

    A partial sighting also carries `planes_body`: {'L','R','T','B'} -> the unit
    normal, in the body frame, of the plane through the camera centre that
    contains that inner edge of the opening (left/right members, top/bottom
    edges), `cam_body` (the camera's position in the body frame, where those
    planes pass) and `half_m` (the opening's half-size). With a horizontal edge
    the fit is complete (pos_body and normal_body as any other, `has_height`);
    with the two members alone pos_body is PROVISIONAL (head-on, at the camera's
    height: enough for the range window), normal_body is None, and the anchor
    completes it from the latched landmark."""

    __slots__ = ("t_cap", "accepted", "reason", "method", "stage", "pos_body", "normal_body",
                 "reproj_px", "range_m", "area_px", "corners_px",
                 "planes_body", "cam_body", "half_m", "has_height")

    def __init__(self, t_cap, accepted=False, reason="", method="", pos_body=None,
                 normal_body=None, reproj_px=float("nan"), area_px=0.0, corners_px=None,
                 planes_body=None, cam_body=None, half_m=0.0, has_height=True, stage=""):
        self.t_cap = float(t_cap)
        self.accepted = bool(accepted)
        self.reason = reason
        self.method = method
        self.stage = stage
        self.pos_body = None if pos_body is None else np.asarray(pos_body, float)
        self.normal_body = None if normal_body is None else np.asarray(normal_body, float)
        self.reproj_px = float(reproj_px)
        self.range_m = float("nan") if self.pos_body is None else float(np.linalg.norm(self.pos_body))
        self.area_px = float(area_px)
        self.corners_px = corners_px
        self.planes_body = planes_body
        self.cam_body = None if cam_body is None else np.asarray(cam_body, float)
        self.half_m = float(half_m)
        self.has_height = bool(has_height)

    @property
    def partial_lr(self):
        """A two-member partial: no height, no normal; the anchor completes it."""
        return self.method == "partial" and not self.has_height

    @property
    def az_rad(self):
        return float("nan") if self.pos_body is None else math.atan2(self.pos_body[1], self.pos_body[0])

    @property
    def el_rad(self):
        return float("nan") if self.pos_body is None else math.atan2(self.pos_body[2], self.pos_body[0])

    def __repr__(self):
        if self.pos_body is None:
            return f"<Sighting t={self.t_cap:.3f} rejected: {self.reason}>"
        return (f"<Sighting t={self.t_cap:.3f} {'ok' if self.accepted else 'rejected'}"
                f"{'' if self.accepted else ' ' + self.reason} {self.method} r={self.range_m:.2f} "
                f"az={math.degrees(self.az_rad):.1f} el={math.degrees(self.el_rad):.1f} "
                f"reproj={self.reproj_px:.2f}>")


def pad_candidate(s, max_range_m=None, max_reproj_px=None):
    """The single gate's sighting as one pad-pitch sample (METHOD 5.4), by
    map_fusion.pad_candidate's rules -- the range window and the reprojection bar ARE
    map_fusion's (PAD_MAX_RANGE_M, pad_reproj_bar: the classical's 1.0 px, v2's 2.0) --
    plus accepted, with its height and a normal. The box's pad sees a clipped ring, so
    these are mostly partial fits with the bottom edge (0103's still frames on gate 1:
    0.35-0.64 px). None if not."""
    import map_fusion
    if max_range_m is None:
        max_range_m = map_fusion.PAD_MAX_RANGE_M
    bar = map_fusion.pad_reproj_bar(s.method, map_fusion.PAD_MAX_REPROJ_PX if max_reproj_px is None else max_reproj_px)
    if (s.accepted and s.has_height and s.pos_body is not None and s.normal_body is not None
            and s.range_m <= max_range_m and (not np.isfinite(s.reproj_px) or s.reproj_px <= bar)):
        return s
    return None


def retilt(s, d, cam_offset):
    """The sighting as it would have been published with the camera tilted `d` rad
    further up: map_fusion.retilt_sighting's rotation about body y, about the CAMERA,
    plus a partial fit's edge planes, which pass through the camera and turn with it."""
    c, sn = math.cos(d), math.sin(d)
    Ry = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])
    off = np.asarray(s.cam_body if s.cam_body is not None else cam_offset, float)
    if s.pos_body is not None:
        s.pos_body = off + Ry @ (s.pos_body - off)
        s.range_m = float(np.linalg.norm(s.pos_body))
    if s.normal_body is not None:
        s.normal_body = Ry @ s.normal_body
    if s.planes_body:
        s.planes_body = {k: Ry @ np.asarray(m, float) for k, m in s.planes_body.items()}
    return s


class GateMeasurement:
    """Frame -> Sighting. Imports gate_detector (and so cv2) on first use.

    Which detector runs is mode() (GATE_DETECTOR_MODES, from --gate-detector
    through GATE_DETECTOR_MODE or the `mode` argument):

      classical        the classical fits alone (the default, and unchanged)
      v2               the corner-centric path alone (_measure_v2); where it has
                       no trusted pose the sighting says so ('v2_no_pose')
      hybrid-v2-first  v2, then the classical fits on the SAME frame where v2
                       accepted nothing (what --gate-detector v2 used to be)
      hybrid-v1-first  the classical fits, then v2 on the SAME frame where they
                       accepted nothing
      V1pV2            v1 plus v2 (spelled `hybrid-merge` before 2026-09-20,
                       still accepted). On the SINGLE gate it is the same thing
                       hybrid-v1-first does -- there is one blob, so "v1 wins this
                       blob" and "v1 wins this frame" are the same sentence. The two
                       modes differ only on the MAP path (gate_detector.observe_all),
                       where a frame has several blobs and V1pV2 adds v2 per blob
                       instead of per frame; see gate_detector._merge_v2_into

    Every mode but 'classical' needs DET_CORNERS_V2 set before gate_detector is
    imported (start_sequence does it), and under it detect() returns contour-less
    stubs, so the classical stage takes _detect_hsv's detections instead.

    Acceptance (METHOD 6.6): reprojection error <= `reproj_max_px` (on the
    2026-09-15 logs no fit under 2 px carries a tilted normal; a third of those
    at 4-8 px do, and they are bad blobs rather than the planar ambiguity), range
    in [`range_min_m`, `range_max_m`] (default 0.6 d .. 1.6 d), the gate normal
    within `normal_tilt_max_deg` of horizontal after the attitude is taken out
    (gates stand on the floor), and for the outer fit the opening not disproven
    (`Detection.opening_ok is not False`).

    Corners: with gate_detector.DET_EDGE_REFINE (on with a real calibration) the
    outer fit is re-solved on `refine_quad_edges`' corners, as observe() does --
    the mask's boundary sits ~2.5 px outside the ring's true edge, which reads
    the range short by 5 px / side_px (0.7 % at 5 m) and doubles its noise
    (pnp_audit section G); the opening's corners are refined inside
    `_inner_opening_corners` itself. `method` says which: 'outer+edges' or
    'outer', 'inner', 'partial'.

    Partial (METHOD 6.6 item 3; under ~2.4 m from the camera no square is whole):
    when the opening itself touches the frame, its edges are fitted as LINES on
    the boundary of the opening region -- the non-red component the near ring
    bounds on both sides (it touches neither the left nor the right frame border
    and is at least `region_min_frac` of the frame; the one holding the
    principal point when it qualifies, else the largest) -- each line the plane
    through the optical centre that contains it. Left and right members are
    required (`line_min_px` of fitted length each at the calibration's native
    1920 px width, scaled with the tap -- 75 px at `--gate-tap-width 960`;
    inliers within `line_inlier_px`); with the top or bottom edge as well the fit is complete
    (`_partial_solve`), else the two planes are handed to the anchor. From a pad
    2.5 m in front of the gate (METHOD 6.6 item 4) the level camera's principal
    point is on the ring's bottom member and the opening is the region above it,
    open to the top border: the members' inner edges ~200 px long (from a
    camera 5 cm off the floor; 240 px from 10 cm; `line_min_px` is 150 so the
    pad has ~50 px in hand, and in flight the members are 500 px and more) and
    the bottom edge, a complete fit, the only one the pad has."""

    def __init__(self, hold_m, reproj_max_px=2.0, normal_tilt_max_deg=20.0,
                 range_min_m=None, range_max_m=None, min_area_px=3000.0,
                 partial=True, line_min_px=150.0, line_inlier_px=3.0, vertical_tol_deg=15.0,
                 region_min_frac=0.02, mode=None):
        self.hold_m = float(hold_m)
        self.reproj_max_px = float(reproj_max_px)
        self.normal_tilt_max = math.radians(normal_tilt_max_deg)
        self.range_min_m = 0.6 * self.hold_m if range_min_m is None else float(range_min_m)
        self.range_max_m = 1.6 * self.hold_m if range_max_m is None else float(range_max_m)
        self.min_area_px = float(min_area_px)
        self.partial = bool(partial)
        self.line_min_px = float(line_min_px)
        self.region_min_frac = float(region_min_frac)
        self.line_inlier_px = float(line_inlier_px)
        self.vertical_tol = math.radians(vertical_tol_deg)
        if mode is not None and resolve_mode(mode) is None:
            raise ValueError(f"mode {mode!r} is not one of {GATE_DETECTOR_MODES}")
        # kept canonical: an alias given here reads back from mode() as its real name
        self._mode = None if mode is None else resolve_mode(mode)
        self._gd = None
        self._det = None
        self.n_frames = 0
        self.n_accepted = 0
        self.last_lines = None          # the partial fit's lines, for a look at the frame
        self.last_region = None         # (how the opening region was picked, its px, candidates)

    def _detector(self):
        if self._det is None:
            import gate_detector as gd          # cv2, the calibration, the mount tilt
            self._gd = gd
            self._det = gd.GateDetector(backend="hsv")
        return self._gd, self._det

    def mode(self):
        """Which of GATE_DETECTOR_MODES this measurement runs: the constructor's
        `mode`, else the GATE_DETECTOR_MODE parameter (start_sequence sets
        it from --gate-detector, params.yaml; the worker gets it), an alias such
        as `hybrid-merge` resolving to its canonical name. With neither named,
        DET_CORNERS_V2 alone still means the hybrid v2 shipped as."""
        m = resolve_mode(self._mode or params.get("GATE_DETECTOR_MODE", live=True) or "")
        if m is not None:
            return m
        gd, _ = self._detector()
        return "hybrid-v2-first" if getattr(gd, "DET_CORNERS_V2", False) else "classical"

    def measure(self, img_bgr, roll, pitch, t_cap):
        """The gate in `img_bgr`, fitted and checked, by this measurement's mode()
        (--gate-detector). `roll`, `pitch` (rad) level the normal; `t_cap` is the
        frame's capture time. Where two stages run they run on the SAME frame, the
        second only when the first has no accepted sighting; `Sighting.stage` says
        which ran. The accepted sighting is returned; with none accepted it is the
        CLASSICAL rejection (its reasons are the familiar ones), except in mode 'v2'
        where v2 is all that ran."""
        gd, det = self._detector()
        self.n_frames += 1
        mode = self.mode()
        if mode in ("v2", "hybrid-v2-first"):
            s = self._measure_v2(gd, det, img_bgr, roll, pitch, t_cap)
            s.stage = "v2"
            if s.accepted or mode == "v2":
                return s
            # where v2 has no trusted pose (the pad's clipped ring, say) the classical
            # fits run on the same frame (detect() returns v2's contour-less stubs
            # under DET_CORNERS_V2, so they get _detect_hsv's)
            s2 = self._measure_classical(gd, det._detect_hsv(img_bgr), img_bgr, roll, pitch, t_cap)
            s2.stage = s.stage = "v2->classical"
            return s2
        # classical first (byte for byte what mode 'classical' does), v2 after it
        # only in hybrid-v1-first, and only when nothing was accepted
        found = det._detect_hsv(img_bgr) if getattr(gd, "DET_CORNERS_V2", False) else det.detect(img_bgr)
        s = self._measure_classical(gd, found, img_bgr, roll, pitch, t_cap)
        s.stage = "classical"
        if s.accepted or mode not in ("hybrid-v1-first", "V1pV2"):
            return s
        s2 = self._measure_v2(gd, det, img_bgr, roll, pitch, t_cap)
        s2.stage = s.stage = "v1->v2"
        return s2 if s2.accepted else s

    def _measure_classical(self, gd, found, img_bgr, roll, pitch, t_cap):
        """The classical fits (v1) on one frame: the largest red blob of `found`,
        the outer square / the opening / the partial lines, and this measurement's
        checks. `found` is the frame's Detections -- det.detect()'s, or
        det._detect_hsv()'s where DET_CORNERS_V2 makes detect() contour-less."""
        dets = [d for d in found if d.label == gd.GATE_LABEL and d.contour is not None]
        if not dets:
            return Sighting(t_cap, reason="no_blob")
        d = max(dets, key=lambda x: float(x.area or 0.0))
        area = float(d.area or 0.0)
        if area < self.min_area_px:
            return Sighting(t_cap, reason="blob_small", area_px=area)
        if not d.clipped:
            corners = gd.quad_corners_from_contour(d.contour)
            half, method = gd.GATE_HALF_SIZE_M, "outer"
            if corners is None:
                return Sighting(t_cap, reason="no_quad", area_px=area)
            if d.opening_ok is False:
                return Sighting(t_cap, reason="no_opening", method=method, area_px=area)
        else:
            # the opening fit needs the opening enclosed by the ring: a hole in the
            # blob. With none (the detector's RETR_CCOMP hierarchy, same mask) the
            # ring is open to the frame edge and _inner_opening_corners would only
            # re-segment the frame to say so (~75 ms at 1080p on the laptop)
            corners = gd._inner_opening_corners(img_bgr, d.bbox_xyxy) if d.holes else None
            half, method = gd.GATE_INNER_HALF_M, "inner"
            if corners is None:
                if not self.partial:
                    return Sighting(t_cap, reason="opening_clipped", method=method, area_px=area)
                return self._partial_counted(img_bgr, dets, area, roll, pitch, t_cap)
        pose = gd.estimate_pose_solvepnp(corners, half_size=half)
        if pose is None:
            s = Sighting(t_cap, reason="pnp_failed", method=method, area_px=area, corners_px=corners)
            return self._partial_fallback(s, img_bgr, dets, area, roll, pitch, t_cap)
        # the same edge refinement observe() applies once a coarse fit is plausible
        if method == "outer" and getattr(gd, "DET_EDGE_REFINE", False) and pose["pos_cam"][0] > 0.0:
            refined = gd.refine_quad_edges(img_bgr, corners, red_inside=True)
            if refined is not None:
                pose_r = gd.estimate_pose_solvepnp(refined, half_size=half)
                if pose_r is not None and pose_r["pos_cam"][0] > 0.0:
                    corners, pose, method = refined, pose_r, "outer+edges"
        pos_body = gd._camera_pos_to_body(pose["pos_cam"])
        normal_body = gd._camera_to_body(pose["normal_cam"])
        s = Sighting(t_cap, method=method, pos_body=pos_body, normal_body=normal_body,
                     reproj_px=pose["reproj_error_px"], area_px=area, corners_px=corners)
        s.accepted, s.reason = self.check(s, roll, pitch)
        if s.accepted:
            self.n_accepted += 1
            return s
        return self._partial_fallback(s, img_bgr, dets, area, roll, pitch, t_cap)

    def _measure_v2(self, gd, det, img_bgr, roll, pitch, t_cap):
        """DET_CORNERS_V2: the corner-centric path (gate_corners_v2; in C++ with
        DET_V2_NATIVE) as the single gate's measurement. The largest candidate not
        judged 'reject' whose pose v2 TRUSTS (>= 4 independent corners, max
        reprojection <= 3 px since 2026-09-19, a vertical gate), then this measurement's own checks
        (range window, reprojection, the levelled normal). v2's normal is the gate's
        +Z, of either sign; here it is turned toward the camera, as the anchor wants."""
        obs = [o for o in det.detect_and_observe_v2(img_bgr) if o.verdict != "reject"]
        if not obs:
            return Sighting(t_cap, reason="no_blob", method="v2")
        good = [o for o in obs if o.pose_trusted and o.normal_body_xyz is not None
                and float(o.area_px or 0.0) >= self.min_area_px]
        if not good:
            area = max(float(o.area_px or 0.0) for o in obs)
            return Sighting(t_cap, reason="v2_no_pose" if area >= self.min_area_px else "blob_small",
                            method="v2", area_px=area)
        o = max(good, key=lambda x: float(x.area_px or 0.0))
        pos = np.asarray(o.pos_body_xyz, float)
        n = np.asarray(o.normal_body_xyz, float)
        if float(n @ pos) > 0.0:
            n = -n
        s = Sighting(t_cap, method=o.method, pos_body=pos, normal_body=n, reproj_px=o.reproj_error_px,
                     area_px=o.area_px, corners_px=o.corners_px)
        s.accepted, s.reason = self.check(s, roll, pitch)
        if s.accepted:
            self.n_accepted += 1
        return s

    def _partial_counted(self, img_bgr, dets, area, roll, pitch, t_cap):
        s = self._partial(img_bgr, dets, area, roll, pitch, t_cap)
        if s.accepted:
            self.n_accepted += 1
        return s

    def _partial_fallback(self, s, img_bgr, dets, area, roll, pitch, t_cap):
        """A clipped ring whose opening fit failed or was rejected: the hole the fit
        was tried on need not be the opening -- on run 0008 (Frodo on the floor 4 m
        from the gate, 2026-09-17) it was a sponsor logo on the bottom member, read
        as an opening 27-73 m away and rejected on 25 of 36 frames, and the partial
        fit never ran. So the partial fit is tried as it would be with no hole at
        all; its sighting stands when accepted, else the opening fit's rejection."""
        if s.method != "inner" or not self.partial:
            return s
        s2 = self._partial(img_bgr, dets, area, roll, pitch, t_cap)
        if s2.accepted:
            self.n_accepted += 1
            return s2
        return s

    def check(self, s, roll, pitch):
        """(accepted, reason) for a fitted sighting; the rules above. A two-member
        partial has no normal to test; its range is the provisional one."""
        if s.pos_body is None or not np.all(np.isfinite(s.pos_body)):
            return False, "nan"
        if s.normal_body is None:
            if not s.partial_lr:
                return False, "nan"
        elif not np.all(np.isfinite(s.normal_body)):
            return False, "nan"
        if s.pos_body[0] <= 0.0:
            return False, "behind"
        if s.range_m < self.range_min_m:
            return False, "too_near"
        if s.range_m > self.range_max_m:
            return False, "too_far"
        if not (s.reproj_px <= self.reproj_max_px):
            return False, "reproj"
        if s.normal_body is not None:
            n_lvl = rot_level(roll, pitch) @ (s.normal_body / max(np.linalg.norm(s.normal_body), 1e-9))
            if abs(float(n_lvl[2])) > math.sin(self.normal_tilt_max):
                return False, "normal_tilted"
        return True, "ok"

    # ------------------------------------------------------------ partial --
    def _partial(self, img_bgr, dets, area, roll, pitch, t_cap):
        """The opening's edges as lines (METHOD 6.6 item 3). `dets` are the frame's
        red Detections; the largest is clipped and `_inner_opening_corners` could
        not enclose its opening."""
        gd, _ = self._detector()
        lines = self._partial_lines(img_bgr, dets)
        self.last_lines = lines
        if lines is None:
            return Sighting(t_cap, reason="partial_region", method="partial", area_px=area)
        if "L" not in lines or "R" not in lines:
            return Sighting(t_cap, reason="partial_members", method="partial", area_px=area)
        planes = {k: self._plane_from_line(v) for k, v in lines.items()}
        rms = math.sqrt(sum(v["rms"] ** 2 * v["n"] for v in lines.values()) / sum(v["n"] for v in lines.values()))
        half = gd.GATE_INNER_HALF_M
        # the members' vanishing direction is the world vertical seen by the camera:
        # a classification slip (a far gate's edge taken for a member) shows here
        dv = np.cross(planes["L"], planes["R"])
        if np.linalg.norm(dv) < 1e-6:
            return Sighting(t_cap, reason="partial_parallel", method="partial", area_px=area)
        dv /= np.linalg.norm(dv)
        if dv[2] < 0.0:
            dv = -dv
        down_cam = self._cam_from_body(rot_level(roll, pitch).T @ np.array([0.0, 0.0, 1.0]))
        if float(dv @ down_cam) < math.cos(self.vertical_tol):
            return Sighting(t_cap, reason="partial_vertical", method="partial", area_px=area,
                            reproj_px=rms)
        planes_body = {k: gd._camera_to_body(m) for k, m in planes.items()}
        cam_body = np.asarray(gd.CAM_OFFSET_BODY, float)
        horiz = "T" if "T" in planes else ("B" if "B" in planes else None)
        if horiz is None:
            # two members: head-on provisional position at the camera's height
            cos2b = -float(planes["L"] @ planes["R"])
            beta = 0.5 * math.acos(max(-1.0, min(1.0, cos2b)))
            if beta < 1e-3:
                return Sighting(t_cap, reason="partial_parallel", method="partial", area_px=area)
            bis = planes["L"] + planes["R"]
            bis /= max(np.linalg.norm(bis), 1e-9)
            pos_cam = (half / math.tan(beta)) * bis
            s = Sighting(t_cap, method="partial", pos_body=gd._camera_pos_to_body(pos_cam),
                         normal_body=None, reproj_px=rms, area_px=area, planes_body=planes_body,
                         cam_body=cam_body, half_m=half, has_height=False)
        else:
            pos_cam, n_cam = self._partial_solve(planes, dv, half)
            if pos_cam is None:
                return Sighting(t_cap, reason="partial_singular", method="partial", area_px=area,
                                reproj_px=rms)
            s = Sighting(t_cap, method="partial", pos_body=gd._camera_pos_to_body(pos_cam),
                         normal_body=gd._camera_to_body(n_cam), reproj_px=rms, area_px=area,
                         planes_body=planes_body, cam_body=cam_body, half_m=half, has_height=True)
        s.accepted, s.reason = self.check(s, roll, pitch)
        return s

    def _cam_from_body(self, v_body):
        """Body -> camera frame (fwd, right, down) for a direction: the inverse of
        gate_detector._camera_to_body."""
        gd, _ = self._detector()
        ct, st = math.cos(gd.CAMERA_TILT), math.sin(gd.CAMERA_TILT)
        x, y, z = v_body
        return np.array([ct * x - st * z, y, st * x + ct * z])

    def _partial_lines(self, img_bgr, dets):
        """gate_detector.partial_lines with this measurement's knobs (the geometry
        moved there 2026-09-17 so the map path ranges a clipped gate too)."""
        gd, _ = self._detector()
        lines, self.last_region = gd.partial_lines(img_bgr, dets, min_area_px=self.min_area_px,
                                                   line_min_px=self.line_min_px, line_inlier_px=self.line_inlier_px,
                                                   region_min_frac=self.region_min_frac)
        return lines

    def _plane_from_line(self, fit):
        gd, _ = self._detector()
        return gd.plane_from_line(fit)

    @staticmethod
    def _partial_solve(planes, dv, half):
        import gate_detector as gd
        return gd.partial_solve(planes, dv, half)


# ============================================================ anchor ======
class GateAnchor:
    """Latch the gate as a world landmark, then fuse every sighting against it.

    `sighting(s, eskf, t_now)` with an accepted Sighting: before the latch it is a
    candidate (the landmark it implies from the estimator's state now -- the
    drone is hovering, so the ~100 ms between capture and now is a few cm); once
    `k_latch` consecutive candidates agree within `agree_m` and `agree_deg` their
    mean is latched. After the latch each sighting is two ESKF updates at
    `cap_us`: the landmark position with noise
        V = I sigma_t^2 + u u^T (sigma_r^2 - sigma_t^2),  u = pos_body / |pos_body|
    (sigma_r = `sigma_r_frac` r along the ray, sigma_t = `sigma_t_frac` r across it)
    and the normal with `normal_sigma_deg`. The defaults are sized from the
    2026-09-15 logs (pnp_audit, edge-refined corners): one fit's range noise is
    0.2 % of range and its constant scale bias under 1 %, which a landmark
    latched from the same fits cancels, so sigma_r = 1 % (5 cm at 5 m) is still
    five times the noise; sigma_t = 2 % (10 cm at 5 m) is not the pixel noise
    (0.14 % at 5 m) but the lever arm of the attitude error the residual is
    meant to correct -- 1.1 deg of tilt at 5 m -- and must stay that wide so real
    sightings are admitted before the coupling has levelled the filter.
    `att_couple` is the landmark update's
    att_gain_scale (1.0: the position residual corrects attitude too -- see the
    module docstring for why, and the numbers). The ESKF's own chi-squared gate
    rejects a flipped normal or a wrong blob; what it accepts is what counts as a
    sighting for the staleness rule.

    Per-fit noise (`fit_sigma`, on; after map_fusion.Noise.V, 2026-09-17): the
    along-ray sigma is also sized from THIS fit's own reprojection error, the
    same propagation the detector's inner path uses -- a relative pixel error is
    a relative range error, dr/r = dpx/px, px the blob's scale (sqrt of its area,
    standing in for the square's side), `px_safety` the measured Monte-Carlo /
    Jacobian ratio ceiling -- and `sigma_r_frac` stays as the floor, so a
    marginal fit is only ever widened, never a good one tightened. On the map
    fusion it improved every metric of run 0044 (closure 0.89 -> 0.70 m). For the
    hold it is a consistency change: with the 2 px acceptance bar the term passes
    the 1 % floor only for fits over ~1.6 px at 5 m (the ring blob is ~575 px of
    scale there: 3.5 * 5 m * 2 px / 575 = 6.1 cm against the 5 cm floor), and a
    sighting without a blob (the toy's, the fake's) keeps the floor. What the
    hold does NOT take from the same day's measurements, and why: the normal is
    fused at every range (MonoRace's cut-off past ~5 m was worse at every setting
    on run 0044, because the gate normal is the filter's only vision path to
    attitude in flight -- the reason `att_couple` is 1 here too), and there is no
    de-rotation, the anchor having no relocalisation path.

    Partial sightings (METHOD 6.6 item 3, holds under 2.5 m) do not latch unless
    `latch_partial` is set, and then only a complete one (a horizontal edge
    seen, so it carries a position and a normal like a square fit): by default
    the landmark comes from the whole-square fits at the pad and on the
    approach; from a pad under ~5 m the level camera sees no whole square and
    the complete partial is all there is (item 4; `latch_method` says what
    latched). A complete partial is fused like any other. A
    two-member partial is completed HERE, inside the filter's rewind, from the
    landmark: the camera is where the two image planes through the members'
    known world lines meet, `m_i . c = m_i . Q_i`, which fixes north and east
    and leaves the height at the estimate, deweighted (`no_height_sigma_m`);
    that update runs with att_gain_scale 0 (the position was computed with the
    filter's own attitude) and carries no normal. `above_m` raises the hold
    point above the opening centre so the top edge stays in frame. Height has
    its own loss rule: no height-carrying sighting for `lost_s` -> land, the
    barometer being out of the loop.

    A transit through the gate (GateHold.begin_transit) takes it out of frame
    on purpose: `expect_blind(t_now, seconds)` suspends the stale and lost
    rules until then -- the hold dead-reckons on the IMU -- and when the budget
    runs out they apply again from the last accepted sighting, so a gate not
    seen again by then lands the drone at once. Sightings that do arrive in the
    window (the partial fits on the way in, the square fits after the turn) fuse
    as ever; from the back side the PnP normal, which points toward the camera,
    is -n_L, and the filter's normal update resolves that sign itself.

    `eskf` is an eskf15.ESKF15 (p, q as attributes; update_landmark_body,
    update_normal_body). Call under whatever lock guards its predict()."""

    def __init__(self, hold_m, k_latch=10, agree_m=0.2, agree_deg=5.0, sigma_r_frac=0.01,
                 sigma_t_frac=0.02, normal_sigma_deg=3.0, stale_s=1.0, lost_s=3.0,
                 acquire_timeout_s=10.0, att_couple=1.0, above_m=0.0, no_height_sigma_m=10.0,
                 latch_partial=False, fit_sigma=True, px_safety=3.5):
        self.hold_m = float(hold_m)
        self.above_m = float(above_m)
        self.att_couple = float(att_couple)
        self.latch_partial = bool(latch_partial)
        self.fit_sigma, self.px_safety = bool(fit_sigma), float(px_safety)
        self.k_latch = int(k_latch)
        self.agree_m, self.agree_cos = float(agree_m), math.cos(math.radians(agree_deg))
        self.sigma_r_frac, self.sigma_t_frac = float(sigma_r_frac), float(sigma_t_frac)
        self.normal_sigma = math.sin(math.radians(normal_sigma_deg))
        self.stale_s, self.lost_s = float(stale_s), float(lost_s)
        self.acquire_timeout_s = float(acquire_timeout_s)
        self.no_height_sigma = float(no_height_sigma_m)
        self.reset()

    def reset(self):
        self.p_L = None                 # world NED, the opening centre
        self.n_L = None                 # unit, horizontal, toward the hold side
        self.t_engaged = None
        self.t_latched = None
        self.t_last_accepted = None
        self.t_last_height = None       # last fused sighting that carried the height
        self.candidates = []            # (p_L_i, n_L_i, method)
        self.latch_method = None        # the methods of the sightings that latched, e.g. 'inner' or 'partial'
        self.n_offered = 0
        self.n_accepted = 0             # fused and accepted by the filter
        self.n_rejected = 0             # offered after the latch, rejected by the filter
        self.n_partial = 0              # of n_accepted, partial (line) sightings
        self.n_partial_lr = 0           # of n_partial, two-member ones completed here
        self.last = None                # (landmark UpdateResult, normal UpdateResult)
        self.t_blind_until = None       # expect_blind: no stale/lost rule before this

    @property
    def latched(self):
        return self.p_L is not None

    def engage(self, t_now):
        self.reset()
        self.t_engaged = float(t_now)

    def expect_blind(self, t_now, seconds):
        """The plan takes the gate out of frame for up to `seconds` from now (a transit
        through it): dead-reckon, no stale or lost rule, until then."""
        self.t_blind_until = float(t_now) + float(seconds)

    def blind_left(self, t_now):
        """Seconds of the blind budget left (0 when none is running)."""
        return 0.0 if self.t_blind_until is None else max(0.0, self.t_blind_until - float(t_now))

    # ---------------------------------------------------------- landmark --
    @staticmethod
    def implied_landmark(s, p, R):
        """(p_L, n_L) a sighting implies for a drone at p with body->world R."""
        p_L = np.asarray(p, float) + R @ s.pos_body
        n = R @ (s.normal_body / max(np.linalg.norm(s.normal_body), 1e-9))
        n[2] = 0.0
        nn = float(np.linalg.norm(n))
        return p_L, (n / nn if nn > 1e-6 else None)

    def _try_latch(self):
        c = self.candidates[-self.k_latch:]
        if len(c) < self.k_latch:
            return False
        P = np.array([x[0] for x in c])
        N = np.array([x[1] for x in c])
        p_mean = P.mean(axis=0)
        n_mean = N.mean(axis=0)
        n_mean /= max(np.linalg.norm(n_mean), 1e-9)
        if np.max(np.linalg.norm(P - p_mean, axis=1)) > self.agree_m:
            return False
        if np.min(N @ n_mean) < self.agree_cos:
            return False
        self.p_L, self.n_L = p_mean, n_mean
        self.latch_method = "+".join(sorted({x[2] for x in c}))
        return True

    def sighting(self, s, eskf, t_now):
        """Feed one Sighting. Returns 'ignored', 'candidate', 'latched', 'fused' or 'rejected'."""
        self.n_offered += 1
        if not s.accepted:
            return "ignored"
        R = eskf.R if hasattr(eskf, "R") else rot_ned(*eskf.euler())
        if not self.latched:
            if s.method == "partial" and not (self.latch_partial and s.has_height):
                return "ignored"
            p_L, n_L = self.implied_landmark(s, eskf.p, R)
            if n_L is None:
                return "ignored"
            self.candidates.append((p_L, n_L, s.method))
            self.candidates = self.candidates[-self.k_latch:]
            if self._try_latch():
                self.t_latched = float(t_now)
                self.t_last_accepted = float(t_now)
                self.t_last_height = float(t_now)
                return "latched"
            return "candidate"
        cap_us = int(round(s.t_cap * 1e6))
        u = s.pos_body / max(s.range_m, 1e-6)
        sr, st = self.sigma_r(s), self.sigma_t_frac * s.range_m
        V = np.eye(3) * st * st + np.outer(u, u) * (sr * sr - st * st)
        if s.partial_lr:
            # the height is not measured: leave it at the estimate, deweighted
            d_b = R.T @ np.array([0.0, 0.0, 1.0])
            V = V + np.outer(d_b, d_b) * self.no_height_sigma ** 2
            r_lm = eskf.update_landmark_body(lambda e: self.complete_partial(s, e), self.p_L, V,
                                             cap_us=cap_us, att_gain_scale=0.0)
            r_n = None
        else:
            # both updates in ONE rewind+replay (eskf15.rewind_scope, as map_fusion.offer
            # does): at 200 Hz IMU a 150-250 ms-old frame replays 30-50 predicts, ~0.5 ms
            # each on the Orin, and two separate apply_at rewinds paid that twice
            with eskf.rewind_scope(cap_us):
                r_lm = eskf.update_landmark_body(s.pos_body, self.p_L, V, cap_us=cap_us,
                                                 att_gain_scale=self.att_couple)
                r_n = eskf.update_normal_body(s.normal_body, self.n_L, self.normal_sigma, cap_us=cap_us)
        self.last = (r_lm, r_n)
        if r_lm is not None and r_lm.accepted:
            self.n_accepted += 1
            self.t_last_accepted = float(t_now)
            if s.has_height:
                self.t_last_height = float(t_now)
            if s.method == "partial":
                self.n_partial += 1
                self.n_partial_lr += int(s.partial_lr)
            return "fused"
        self.n_rejected += 1
        return "rejected"

    def sigma_r(self, s):
        """The along-ray sigma for one sighting: `sigma_r_frac` of range as the floor,
        lifted by the fit's own reprojection error when it has a blob to scale it by
        (map_fusion.Noise.V's rule; see the class docstring)."""
        r = float(s.range_m)
        floor = self.sigma_r_frac * r
        if not self.fit_sigma or not (s.area_px > 0.0):
            return floor
        px = math.sqrt(s.area_px)
        e = s.reproj_px if np.isfinite(s.reproj_px) else 2.0
        return max(floor, self.px_safety * r * max(e, 0.5) / px)

    def complete_partial(self, s, eskf):
        """A two-member partial sighting -> pos_body, from the filter's state (its
        attitude and height, at whatever epoch it is in) and the latched landmark.
        The members are the vertical world lines through Q_L = p_L + h e_L and
        Q_R = p_L - h e_L, e_L = z x n_L (image-left as the hold looks at the gate);
        the sighting's planes pass through the camera c, so m_i . c = m_i . Q_i for
        both, a 2x2 solve for the camera's north and east with its height taken
        from the estimate; the body origin is the camera less the lever arm."""
        R = eskf.R if hasattr(eskf, "R") else rot_ned(*eskf.euler())
        p = np.asarray(eskf.p, float)
        cam = s.cam_body if s.cam_body is not None else np.zeros(3)
        c_est = p + R @ cam
        e_L = np.cross([0.0, 0.0, 1.0], self.n_L)
        e_L /= max(np.linalg.norm(e_L), 1e-9)
        if float((c_est - self.p_L) @ self.n_L) < 0.0:
            e_L = -e_L                           # seen from the back (after a transit): image-left is the other member
        Q = {"L": self.p_L + s.half_m * e_L, "R": self.p_L - s.half_m * e_L}
        A, b = [], []
        for k in ("L", "R"):
            m_w = R @ s.planes_body[k]
            A.append(m_w[:2])
            b.append(float(m_w @ Q[k]) - m_w[2] * c_est[2])
        A, b = np.array(A), np.array(b)
        det = float(np.linalg.det(A))
        if abs(det) < 0.05:
            return R.T @ (self.p_L - p)          # no information: a zero innovation
        c = np.array([*np.linalg.solve(A, b), c_est[2]])
        return R.T @ (self.p_L - (c - R @ cam))

    # -------------------------------------------------------- references --
    def references(self):
        """(p_ref NED (3,), yaw_ref) of the hold point -- `hold_m` in front of the
        opening, `above_m` above its centre -- or None before the latch."""
        if not self.latched:
            return None
        p_ref = self.p_L + self.hold_m * self.n_L - np.array([0.0, 0.0, self.above_m])
        yaw_ref = math.atan2(-self.n_L[1], -self.n_L[0])
        return p_ref, yaw_ref

    def hold_mode(self, t_now):
        """'acquire' before the latch, then 'position' | 'velocity' (stale) | 'land' (lost,
        the height lost, or nothing latched within acquire_timeout_s). Inside a blind
        budget (expect_blind) always 'position': the drone dead-reckons through it."""
        t_now = float(t_now)
        if not self.latched:
            if self.t_engaged is not None and t_now - self.t_engaged > self.acquire_timeout_s:
                return "land"
            return "acquire"
        if self.t_blind_until is not None and t_now < self.t_blind_until:
            return "position"
        age = t_now - self.t_last_accepted
        if age > self.lost_s or self.height_age(t_now) > self.lost_s:
            return "land"
        if age > self.stale_s:
            return "velocity"
        return "position"

    def age(self, t_now):
        return float("nan") if self.t_last_accepted is None else float(t_now) - self.t_last_accepted

    def height_age(self, t_now):
        return float("nan") if self.t_last_height is None else float(t_now) - self.t_last_height


# ============================================================ approach ====
class LineSlew:
    """A reference moving from p0 to p1 (3-D) along the straight line, trapezoidal
    speed by distance: accelerate at `accel`, cruise at `v_max`, decelerate by the
    distance left, sqrt(2 a d), so it arrives at rest. `update(dt)` ->
    (p_ref, v_ref, a_ff, done); v_ref and a_ff are for the hover law's feed-forward."""

    def __init__(self, p0, p1, v_max=0.3, accel=0.15):
        self.p0 = np.asarray(p0, float).copy()
        self.p1 = np.asarray(p1, float).copy()
        d = self.p1 - self.p0
        self.L = float(np.linalg.norm(d))
        self.u = d / self.L if self.L > 1e-9 else np.zeros(3)
        self.v_max, self.accel = float(v_max), float(accel)
        self.s = 0.0
        self.v = 0.0
        self.done = self.L <= 1e-6

    def update(self, dt):
        dt = max(1e-3, float(dt))
        if self.done:
            return self.p1.copy(), np.zeros(3), np.zeros(3), True
        remaining = max(0.0, self.L - self.s)
        v_new = min(self.v + self.accel * dt, self.v_max, math.sqrt(2.0 * self.accel * remaining))
        a_along = (v_new - self.v) / dt
        self.v = v_new
        self.s = min(self.L, self.s + self.v * dt)
        if self.L - self.s <= 1e-3 and self.v < 0.02:
            self.done = True
            self.s, self.v = self.L, 0.0
            return self.p1.copy(), np.zeros(3), np.zeros(3), True
        return self.p0 + self.s * self.u, self.v * self.u, a_along * self.u, False

    @staticmethod
    def duration_of(length, v_max, accel):
        """Nominal time of a slew of `length` m: the trapezoid, or the triangle when
        there is no room to cruise."""
        L, v, a = abs(float(length)), float(v_max), max(float(accel), 1e-6)
        d_ramp = 0.5 * v * v / a
        if L < 2.0 * d_ramp:
            return 2.0 * math.sqrt(L / a)
        return 2.0 * v / a + (L - 2.0 * d_ramp) / v


class YawSlew:
    """A yaw reference turning by a SIGNED angle (positive right, clockwise from above,
    as NED yaw) at a constant rate: the turn goes the way asked, not the short way.
    `update(dt)` -> (yaw_ref, done)."""

    def __init__(self, yaw0, turn, rate):
        self.yaw0, self.turn = float(yaw0), float(turn)
        self.rate = max(abs(float(rate)), 1e-6)
        self.duration = abs(self.turn) / self.rate
        self.s = 0.0                    # radians turned so far, unsigned
        self.done = self.duration <= 1e-6

    def update(self, dt):
        self.s = min(abs(self.turn), self.s + self.rate * max(1e-3, float(dt)))
        if self.s >= abs(self.turn) - 1e-9:
            self.done = True
        return wrap_pi(self.yaw0 + math.copysign(self.s, self.turn)), self.done


# ============================================================ the law =====
class GateHold:
    """The hover law with its reference driven by the anchor.

    Phases (`out["phase"]`): ACQUIRE -- holding the engage point on the IMU-only
    estimate while the anchor latches; APPROACH -- the reference slews to the hold
    point; HOLD -- there. `out["land"]` is set when the anchor says so (nothing
    latched in time, or sightings lost); the sequence lands from wherever it is.
    `hover` is a hover_controller.HoverController (built here from the gains and
    curves unless one is passed).

    The transit (`begin_transit`, called by the sequence once the hold is settled;
    `transit_m` > 0): TRANSIT -- the reference slews on a straight line from the
    hold point THROUGH the opening centre to the exit point `transit_m` behind
    it, nose as it was (along -n_L, the line's direction), at `transit_mps`;
    TURN -- at the exit point the yaw reference turns by `turn_deg` (positive
    right; 180 faces the gate's back) at `turn_dps`; REHOVER -- the reference
    slews to the re-hover point, `rehover_behind_m` behind the opening centre
    (default: the exit point) and `rehover_right_m` to the right as the transit
    looks, at the hold's height, and stays. `turn_start_m` starts the yaw turn
    once the reference is that far past the opening and still moving (default
    1 m; None: at the exit point, after the move): the turn is what brings the
    gate back into frame, and every second of it spent standing at the exit
    point is a second of dead reckoning -- the toy leaves the last fix with
    0.2 deg of tilt it cannot see (0.034 m/s^2, quadratic), 3.8 m of drift over
    a 14.8 s blind window with the turn at the exit, 2.4 m over 9.9 s with the
    turn from 1 m past the plane (test_gate_hold.py 2g). The whole plan is fixed in the world
    from the latched landmark the moment it begins: the anchor's p_L and n_L
    never move, the estimate is what vision corrects. Through the plan the gate
    is out of frame from a little before the opening until the turn is done, so
    the anchor is told to expect that (`expect_blind`: the nominal time of the
    three moves plus `blind_margin_s`) and the hold dead-reckons on the IMU
    through it; at the re-hover point the gate is in frame again from its back,
    the sightings fuse and the hover is corrected. If none has by the end of the
    budget the anchor's lost rule lands the drone where it is.

    `out["settled"]`: in HOLD and REHOVER, the position within `settle_m` (all
    three axes), the speed under `settle_mps` and the yaw within `settle_deg`
    of the reference for `settle_s` running -- what the sequence waits for before
    the transit. `out["arrived"]`: the re-hover slew is done."""

    def __init__(self, gains, curves, stick_signs=(1.0, 1.0, 1.0), anchor=None, hover=None,
                 approach_mps=0.3, approach_accel=0.15, arrive_m=0.15,
                 settle_m=0.15, settle_mps=0.2, settle_deg=10.0, settle_s=1.0,
                 transit_m=0.0, transit_mps=0.5, transit_accel=0.25, turn_deg=180.0, turn_dps=30.0,
                 turn_start_m=1.0, rehover_behind_m=None, rehover_right_m=0.0, blind_margin_s=3.0):
        import hover_controller as hc
        self.hover = hover or hc.HoverController(gains, curves, stick_signs, hold="position")
        self.anchor = anchor or GateAnchor(5.0)
        self.approach_mps, self.approach_accel = float(approach_mps), float(approach_accel)
        self.arrive_m = float(arrive_m)
        self.settle_m, self.settle_mps = float(settle_m), float(settle_mps)
        self.settle_cos, self.settle_s = math.cos(math.radians(settle_deg)), float(settle_s)
        self.transit_m, self.transit_mps, self.transit_accel = float(transit_m), float(transit_mps), float(transit_accel)
        self.turn, self.turn_rate = math.radians(turn_deg), math.radians(turn_dps)
        self.turn_start_m = self.transit_m if turn_start_m is None else min(float(turn_start_m), self.transit_m)
        self.rehover_behind_m = self.transit_m if rehover_behind_m is None else float(rehover_behind_m)
        self.rehover_right_m = float(rehover_right_m)
        self.blind_margin_s = float(blind_margin_s)
        self.phase = "ACQUIRE"
        self.slew = None
        self.yaw_slew = None
        self.plan = None
        self.s_turn = None              # TRANSIT: the slew distance at which the turn starts
        self.p_ref = None
        self.yaw_ref = 0.0
        self.z_ref_up = 0.0
        self.t_still = None             # when the settle test last became true
        self.settled = False
        self.arrived = False

    def engage(self, t_now, p, yaw, z_up, throttle_now=None, keep_anchor=False):
        """At the hover point: hold it while the anchor latches. `keep_anchor`: the
        anchor has been fed since the pad (start_sequence feeds it from engage, so the
        ESKF is already gate-corrected through the takeoff and the hover); if it is
        latched, plan the approach at once instead of acquiring again."""
        p = np.asarray(p, float)
        if throttle_now is not None:
            self.hover.reset(throttle_now)
        self.hover.hold = "position"
        self.hover.set_reference(p[:2], yaw)
        self.z_ref_up = float(z_up)
        self.p_ref = np.array([p[0], p[1], -float(z_up)])
        self.yaw_ref = float(yaw)
        self.phase = "ACQUIRE"
        self.slew = None
        self.yaw_slew = None
        self.plan = None
        self.s_turn = None
        self.t_still = None
        self.settled = False
        self.arrived = False
        if keep_anchor and self.anchor.t_engaged is not None:
            if self.anchor.latched:
                self._plan_approach()
        else:
            self.anchor.engage(t_now)

    def _plan_approach(self):
        p_hold, self.yaw_ref = self.anchor.references()
        self.slew = LineSlew(self.p_ref, p_hold, self.approach_mps, self.approach_accel)
        self.phase = "APPROACH"

    def sighting(self, s, eskf, t_now):
        """Pass-through to the anchor; on the latch, plan the approach from the
        current reference to the hold point."""
        r = self.anchor.sighting(s, eskf, t_now)
        if r == "latched":
            self._plan_approach()
        return r

    # ------------------------------------------------------------ transit --
    def plan_transit(self):
        """The transit's points from the latched landmark, or None before the latch:
        dict(p_exit, p_rehover, yaw_transit, yaw_rehover, t_transit, t_turn, t_rehover,
        blind_s). Pure: nothing is changed."""
        if not self.anchor.latched or self.transit_m <= 0.0:
            return None
        an = self.anchor
        fwd = -an.n_L                                            # through the gate
        right = np.cross([0.0, 0.0, 1.0], fwd)                   # as the transit looks
        right /= max(np.linalg.norm(right), 1e-9)
        p_exit = an.p_L + self.transit_m * fwd
        p_rehover = (an.p_L + self.rehover_behind_m * fwd + self.rehover_right_m * right
                     - np.array([0.0, 0.0, an.above_m]))
        yaw_transit = math.atan2(fwd[1], fwd[0])
        yaw_rehover = wrap_pi(yaw_transit + self.turn)
        t_transit = LineSlew.duration_of(np.linalg.norm(p_exit - self.p_ref), self.transit_mps, self.transit_accel)
        t_turn = abs(self.turn) / max(self.turn_rate, 1e-6)
        t_rehover = LineSlew.duration_of(np.linalg.norm(p_rehover - p_exit), self.transit_mps, self.transit_accel)
        u = p_exit - self.p_ref
        u /= max(np.linalg.norm(u), 1e-9)
        s_turn = float((an.p_L - self.p_ref) @ u) + self.turn_start_m      # along the slew, past the plane
        return {"p_exit": p_exit, "p_rehover": p_rehover, "yaw_transit": yaw_transit, "yaw_rehover": yaw_rehover,
                "t_transit": t_transit, "t_turn": t_turn, "t_rehover": t_rehover, "s_turn": s_turn,
                "blind_s": t_transit + t_turn + t_rehover + self.blind_margin_s}     # the turn may overlap: conservative

    def begin_transit(self, t_now):
        """From the hold: fix the plan in the world, tell the anchor how long the gate
        may be out of frame, and start the slew through the opening. Returns the plan,
        or None (not in HOLD, not latched, no transit configured)."""
        if self.phase != "HOLD":
            return None
        plan = self.plan_transit()
        if plan is None:
            return None
        self.plan = plan
        self.slew = LineSlew(self.p_ref, plan["p_exit"], self.transit_mps, self.transit_accel)
        self.yaw_slew = None
        self.s_turn = plan["s_turn"]
        self.anchor.expect_blind(t_now, plan["blind_s"])
        self.t_still, self.settled, self.arrived = None, False, False
        self.phase = "TRANSIT"
        return plan

    def _settle(self, t_now, p, v, yaw):
        """The settle test in HOLD and REHOVER: within settle_m of the reference (all
        three axes), under settle_mps, the yaw within settle_deg, for settle_s running."""
        err = float(np.linalg.norm(self.p_ref - p[:3])) if p.shape[0] >= 3 else float(np.linalg.norm(self.p_ref[:2] - p[:2]))
        still = (err < self.settle_m and float(np.linalg.norm(v)) < self.settle_mps
                 and math.cos(wrap_pi(self.yaw_ref - yaw)) > self.settle_cos)
        if still:
            self.t_still = t_now if self.t_still is None else self.t_still
        else:
            self.t_still = None
        self.settled = self.t_still is not None and t_now - self.t_still >= self.settle_s
        return err

    def step(self, dt, t_now, p, v, roll, pitch, yaw, w_body, z_up, vz_up,
             hover_throttle=None):
        p = np.asarray(p, float)
        v = np.asarray(v, float)
        mode = self.anchor.hold_mode(t_now)
        land = mode == "land"
        v_ref, a_ff = np.zeros(3), np.zeros(3)
        if self.phase == "APPROACH" and self.slew is not None:
            self.p_ref, v_ref, a_ff, done = self.slew.update(dt)
            if done:
                self.phase = "HOLD"
        elif self.phase == "TRANSIT":
            self.p_ref, v_ref, a_ff, done = self.slew.update(dt)
            if self.yaw_slew is None and (done or self.slew.s >= self.s_turn):
                self.yaw_slew = YawSlew(self.yaw_ref, self.turn, self.turn_rate)   # turn_start_m past the plane, or at the exit
            if self.yaw_slew is not None:
                self.yaw_ref, ydone = self.yaw_slew.update(dt)
            if done:
                self.phase = "TURN"
        elif self.phase == "TURN":
            self.yaw_ref, done = self.yaw_slew.update(dt)
            if done:
                self.slew = LineSlew(self.p_ref, self.plan["p_rehover"], self.transit_mps, self.transit_accel)
                self.phase = "REHOVER"
        elif self.phase == "REHOVER" and not self.arrived:
            self.p_ref, v_ref, a_ff, done = self.slew.update(dt)
            self.arrived = done
        if self.phase != "ACQUIRE":
            self.hover.set_reference(self.p_ref[:2], self.yaw_ref)
            self.z_ref_up = -float(self.p_ref[2])
        err = float("nan")
        if self.phase == "HOLD" or (self.phase == "REHOVER" and self.arrived):
            err = self._settle(t_now, p, v, yaw)
        else:
            self.t_still, self.settled = None, False
        # stale: damp velocity only; lost: keep damping while the sequence lands
        # passed to step() below rather than written onto the controller
        hold = "position" if mode in ("acquire", "position") else "velocity"
        out = self.hover.step(dt, p, v, roll, pitch, yaw, w_body, z_up, vz_up, self.z_ref_up,
                              -float(v_ref[2]), v_ref_ne=v_ref[:2], a_ff_ne=a_ff[:2],
                              hold=hold, hover_throttle=hover_throttle)
        out.update({"phase": self.phase, "mode": mode, "land": land, "p_ref": self.p_ref.copy(),
                    "yaw_ref": self.yaw_ref, "z_ref_up": self.z_ref_up, "v_ref": v_ref,
                    "latched": self.anchor.latched, "age": self.anchor.age(t_now),
                    "settled": self.settled, "arrived": self.arrived, "hold_err": err,
                    "blind_left": self.anchor.blind_left(t_now)})
        return out
