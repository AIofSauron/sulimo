"""Geometry the preflight checks and the parser need before anything flies.

Pure move out of start_sequence.py (2026-09-20). What the camera can see from
where, the circle's field-of-view check, the gate's usable range window, and the
geofence box derived from the path the tracker will actually fly.
"""
import math
import os

import numpy as np

from seqlib.consts import GATE_CENTRE_ABOVE_FLOOR_M

def camera_field():
    """The camera's field as the detector will use it: from flight_client/camera_model
    (this drone's calibration, scaled by DET_CALIB_FRAME_W when the tap is set), as
    dict(az_min, az_max, el_min, el_max) in rad off the optical axis -- asymmetric,
    from the principal point -- and the mount tilt (rad, up-positive) that axis has
    off the body's x, and the focal length fx and the width (px, at that scale). Frodo: -36.9..+37.0 deg by
    +21.7 (up) / -24.2 (down)."""
    import camera_model as cm
    return {"az_min": -math.atan2(cm.CX, cm.FX), "az_max": math.atan2(cm.IMG_W - cm.CX, cm.FX),
            "el_min": -math.atan2(cm.IMG_H - cm.CY, cm.FY), "el_max": math.atan2(cm.CY, cm.FY),
            "tilt": float(cm.CAMERA_TILT_RAD), "fx": float(cm.FX), "width": int(cm.IMG_W), "source": os.path.basename(os.path.dirname(str(cm.CALIB_SOURCE)))
            if cm.CALIB_SOURCE else "sim pinhole"}


def make_circle(a, p0, yaw0):
    """The circle the --circle-* flags describe, from p0 facing yaw0: a CircleFollower
    (--circle-mode follow) or a CircleReference (track), hover_controller.py."""
    import hover_controller as hc
    cls = hc.CircleFollower if a.circle_mode == "follow" else hc.CircleReference
    return cls(p0, yaw0, a.circle_radius, a.circle_speed, laps=a.circle_laps,
               direction=+1 if a.circle_dir == "right" else -1, ramp_s=a.circle_ramp_s, yaw_mode=a.circle_yaw,
               centre_bearing=None if a.circle_centre is None else hc.CENTRE_BEARINGS[a.circle_centre])


def course_fence_box(a):
    """(n_min, n_max, e_min, e_max, up_max) m of the fence for --law course (2026-09-18, in
    place of the whole-course +-26 m / 5 m): the N/E extent of the path the tracker will fly
    -- from a hover point over the pad to where it stops (--course-stop-after-gate + the stop
    distance, else both laps), the pad included -- +- --fence-margin-m, and its highest point
    + --fence-up-margin-m. For --course-law se3 with a table, the table's own NED positions
    bound the box (so a stationary cage se3 hover stays inside the cage net rather than reaching
    out to the distant visual gate)."""
    if getattr(a, "course_law", None) == "se3" and getattr(a, "course_se3_table", None):
        tab_path = os.path.expanduser(a.course_se3_table)
        if os.path.isfile(tab_path):
            rows = np.loadtxt(tab_path, delimiter=",", skiprows=1)
            if rows.ndim == 1:
                rows = rows[None, :]
            pts = np.vstack([rows[:, 2:5], [[0.0, 0.0, 0.0]], [[0.0, 0.0, -a.hover_alt]]])
            m = a.fence_margin_m
            return (min(float(pts[:, 0].min()) - m, -a.fence_back_m), float(pts[:, 0].max()) + m,
                    float(pts[:, 1].min()) - m, float(pts[:, 1].max()) + m, float((-pts[:, 2]).max()) + a.fence_up_margin_m)
    import course_path
    cp = course_path.CoursePath(np.array([0.0, 0.0, -a.hover_alt]), course_path.race_path(a.course_knots))
    s_end = cp.stop_at(a.course_stop_after_gate, a.course_stop_past_m)
    pts = np.vstack([[cp.at(s)[0] for s in np.arange(0.0, s_end + 0.1, 0.1)], [[0.0, 0.0, 0.0]]])
    m = a.fence_margin_m
    # behind the start (south: the start box faces north) the box reaches --fence-back-m
    # from the pad, so a drone placed a little back of the box still takes off inside it
    return (min(float(pts[:, 0].min()) - m, -a.fence_back_m), float(pts[:, 0].max()) + m,
            float(pts[:, 1].min()) - m, float(pts[:, 1].max()) + m, float((-pts[:, 2]).max()) + a.fence_up_margin_m)


def gate_range_window(a):
    """(min, max) m of the detector's accepted range for --gate-source camera: 0.6 x the
    hold (or the pad's --gate-range-m) to 1.6 x the larger of the two -- the pad's fits and
    the hold's. With --circle-radius the lap's own range to a gate --gate-range-m ahead
    of the pad (nominal, at --hover-alt with the centre 1.35 m up) widens it: 0.8 x the
    lap's nearest to 1.25 x its farthest, the PnP reading 0.9 x the tape all day."""
    import hover_controller as hc
    d = a.gate_hold_m if a.gate_hold_m > 0 else a.gate_range_m
    r_min, r_max = 0.6 * d, 1.6 * max(d, a.gate_range_m)
    if a.circle_radius > 0:
        v = hc.circle_landmark_view(make_circle(a, (0.0, 0.0), 0.0), (a.gate_range_m, 0.0))
        lap = np.hypot(v["range_h"], a.hover_alt - GATE_CENTRE_ABOVE_FLOOR_M)
        r_min, r_max = min(r_min, 0.8 * float(lap.min())), max(r_max, 1.25 * float(lap.max()))
    return r_min, r_max


# The --gate-detector modes that run v2's corner path (gate_corners_v2 / native/detector_v2): every mode but `classical`
# (seqlib.args: v2_mode) and `learned` (the main net). A preset (V3) is its base mode here (a.gate_detector_mode: V3 is V1pV2).
V2_CORNER_MODES = ("v2", "hybrid-v2-first", "hybrid-v1-first", "V1pV2")
# A corner the v2 corner stage takes lies this far inside the picture (gate_v2_core.hpp CornerConfig::border_margin_px,
# gate_corners_v2.CornerConfig.border_margin_px: a corner within it is a frame cut, not the gate's), px of the frames the
# detector runs on (--gate-tap-width)
V2_CORNER_BORDER_MARGIN_PX = 3.0
# GSC (the out-of-frame net; on whenever the fusion takes its partial rows, --gate-map-partial: the gpn preset of ml_gsc and
# v3_gsc) finds a gate from one side of its ring: the side's two outer corners this far (deg) inside the picture. Measured
# 2026-11-21, ml_gsc in Gazebo (camera stage, 10 ms exposure), 25 deg camera, gate 1 at 7.3 m, the hover stepped 1.39 -> 2.8 m:
# accepted gate-1 rows on every frame GSC took (20-22 a second, worst gap 0.08 s) with the 2+2 top strip in view, down to its
# inner corners 0.1 deg inside the edge; with only the top bar in view (outer TL TR), the same rate while those two corners were
# 3.5 deg or more inside (worst gap 0.40 s at 3.1-4.9 deg), a quarter of it at 2.5-3, almost none at 2-2.5, none under 2.
GSC_EDGE_MARGIN_DEG = 4.0


def gate_corners_in_frame(p_lens_ned, g, cam, inner_half_m, outer_half_m, margin_px=0.0, margin_deg=0.0, R_nb=None):
    """Which of map gate `g`'s eight corners (inner TL TR BR BL, then outer TL TR BR BL: gate_corners_v2's uv8 order) are
    inside the picture from a LEVEL camera at `p_lens_ned` with the nose north and the mount's tilt `cam["tilt"]`
    (camera_field): a pinhole test against the field's four edges, each moved `margin_px` (at cam["fx"]) and `margin_deg`
    inward; no distortion (0.1 deg on Gollum's lens). `R_nb` (3x3, body FRD to NED): the body's attitude instead of level with
    the nose north (tools/traj/vis_gaps.py: the view along a planned trajectory). Returns (in8, clear_deg): eight bools, and how
    far (deg) the in-frame corner nearest an edge of the field is from that edge (nan when none is in frame)."""
    t = cam["tilt"]
    o = np.array([math.cos(t), 0.0, -math.sin(t)])           # the optical axis in the body (FRD)
    dn = np.array([math.sin(t), 0.0, math.cos(t)])           # the picture's down
    mg = float(margin_px) / float(cam["fx"]) if margin_px else 0.0
    md = math.radians(float(margin_deg or 0.0))
    u_lo, u_hi = math.tan(cam["az_min"]), math.tan(cam["az_max"])
    v_lo, v_hi = -math.tan(cam["el_max"]), -math.tan(cam["el_min"])
    w_lo, w_hi = math.tan(cam["az_min"] + md), math.tan(cam["az_max"] - md)        # the field less margin_deg
    h_lo, h_hi = -math.tan(cam["el_max"] - md), -math.tan(cam["el_min"] + md)
    p = np.asarray(p_lens_ned, float)
    c = np.asarray(g["p"], float)
    ax = np.asarray(g["axis"], float)
    right = np.array([-ax[1], ax[0], 0.0])
    right /= max(float(np.linalg.norm(right)), 1e-9)
    up = np.array([0.0, 0.0, -1.0])
    in8, clear = [], math.inf
    for half in (inner_half_m, outer_half_m):
        for sr, su in ((-1, 1), (1, 1), (1, -1), (-1, -1)):   # TL TR BR BL, `su` up
            b = c + half * (sr * right + su * up) - p         # body = world: level, nose north
            if R_nb is not None:
                b = np.asarray(R_nb, float).T @ b
            depth = float(b @ o)
            if depth <= 0.1:
                in8.append(False)
                continue
            u, v = float(b[1]) / depth, float(b @ dn) / depth
            ok = max(u_lo + mg, w_lo) <= u <= min(u_hi - mg, w_hi) and max(v_lo + mg, h_lo) <= v <= min(v_hi - mg, h_hi)
            in8.append(ok)
            if ok:
                d = lambda x, y: abs(math.degrees(math.atan(x) - math.atan(y)))   # noqa: E731
                clear = min(clear, d(u, u_lo), d(u, u_hi), d(v, v_lo), d(v, v_hi))
    return in8, (clear if math.isfinite(clear) else float("nan"))


def _three_collinear(pts):
    """True when some three of the 2-D points lie on one line."""
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                (x1, y1), (x2, y2), (x3, y3) = pts[i], pts[j], pts[k]
                if abs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)) < 1e-9:
                    return True
    return False


def v2_fittable(in8, min_corners=4, ring_span=False):
    """Whether v2's corner path can RANGE a gate from the view `in8` (gate_corners_in_frame) -- the geometry, not the image:
      (1) at least max(4, `min_corners`) of the eight corners in the picture: corners_extract.cpp pose_stage trusts a pose on
          four or more independent (measured) corners, and the localize filter (filter_v2.cpp) wants
          DET_V2_FILTER_MIN_CONFIRMED of them refiner-confirmed (its 'strong fit' alternative needs six points);
      (2) four corners with no three on a line (the concentric squares' diagonals, outer TL / inner TL / inner BR / outer BR:
          a rank-deficient homography for any PnP; gate_detector._det8_collinear_free refuses the same set);
      (3) under DET_V2_RING_SPAN, three or more of ONE ring (gate_detector.ring_span_ok, publish_v2.cpp: a 2+2 edge strip
          then goes out as a bearing).
    The whole opening and the whole ring pass; so does the 2+2 top strip (inner TL TR + outer TL TR) of a gate whose bottom
    half is under the picture -- the `v2+pnp+trusted+mixed` fit V3 ranged gate 1 from, at 7.3 m, through the 25 deg camera's
    whole climb and hover in Gazebo (blind_start)."""
    n = sum(bool(x) for x in in8)
    if n < max(4, int(min_corners)):
        return False
    if ring_span and max(sum(bool(x) for x in in8[:4]), sum(bool(x) for x in in8[4:])) < 3:
        return False
    if n == 4:
        from seqlib.consts import GATE_OPENING_HALF_M, GATE_RING_HALF_M
        sq = ((-1.0, 1.0), (1.0, 1.0), (1.0, -1.0), (-1.0, -1.0))
        k = GATE_OPENING_HALF_M / GATE_RING_HALF_M
        model = [(k * x, k * y) for x, y in sq] + list(sq)
        if _three_collinear([model[i] for i in range(8) if in8[i]]):
            return False
    return True


def gsc_findable(in8):
    """Whether GSC finds a gate from the view `in8` (gate_corners_in_frame at GSC_EDGE_MARGIN_DEG): both outer corners of one
    side of the ring in the picture, i.e. a whole bar of the gate in view (GSC_EDGE_MARGIN_DEG's measurement: the top bar)."""
    o = [bool(x) for x in in8[4:8]]
    return any(o[i] and o[(i + 1) % 4] for i in range(4))


def openings_in_frame(p_lens_ned, gates, cam, inner_half_m, max_range_m, rule="whole", min_corners=4, ring_span=False,
                      margin_px=0.0, outer_half_m=None, margin_deg=0.0):
    """The map openings the run's detector can range-fit from a LEVEL camera at `p_lens_ned` with the nose north (the start
    box's heading; gate 1 is ahead) and the mount's tilt `cam["tilt"]` (camera_field), whose centre is within `max_range_m`
    (the far bound past which a fit is published bearing-only). `rule` (blind_rule):
      "whole"  the four inner corners all inside the picture: a whole opening (the simulator's corner camera,
               native/sim/corner_sensor.cpp, reports nothing less; so the --gate-source fake runs and classical);
      "v2"     v2_fittable on the eight corners, each `margin_px` inside the picture (the v2 corner path: V1pV2, V3);
      "gsc"    gsc_findable: one side of the ring, its two outer corners `margin_deg` inside the picture (GSC on).
    Returns the labels."""
    from seqlib.consts import GATE_RING_HALF_M
    outer = GATE_RING_HALF_M if outer_half_m is None else float(outer_half_m)
    p = np.asarray(p_lens_ned, float)
    out = []
    for g in gates:
        if float(np.linalg.norm(np.asarray(g["p"], float) - p)) > max_range_m:
            continue
        if rule == "gsc":
            in8, _ = gate_corners_in_frame(p, g, cam, inner_half_m, outer, margin_deg=margin_deg)
            ok = gsc_findable(in8)
        elif rule == "v2":
            in8, _ = gate_corners_in_frame(p, g, cam, inner_half_m, outer, margin_px)
            ok = v2_fittable(in8, min_corners, ring_span)
        else:
            in8, _ = gate_corners_in_frame(p, g, cam, inner_half_m, outer, 0.0)
            ok = all(in8[:4])
        if ok:
            out.append(str(g["label"]))
    return out


def blind_rule(a):
    """(rule, min_corners, ring_span, margin): the view the run's detectors find a gate from, for openings_in_frame. On a
    camera run (--gate-source camera):
      "gsc"    GSC's rows are fused (--gate-map-partial, the gpn preset: ml_gsc, the drone's default, and v3_gsc): one side
               of the ring, its two outer corners GSC_EDGE_MARGIN_DEG (the margin, deg) inside the picture;
      "v2"     else a --gate-detector on v2's corner path (V2_CORNER_MODES; V3 resolves to V1pV2), with
               DET_V2_FILTER_MIN_CONFIRMED (when DET_V2_LOCALIZE_FILTER) and DET_V2_RING_SPAN as the run resolved them and the
               corner stage's border margin (px);
      "whole"  else: classical, and learned without GSC (the main net's 2+2 strip fit goes out unranged under ml_gsc's
               DET_V2_RING_SPAN and the fusion leaves it ambiguous: measured, none accepted).
    "whole" on --gate-source fake: the simulator's corner camera reports nothing less."""
    import params
    mode = getattr(a, "gate_detector_mode", None) or getattr(a, "gate_detector", None)
    if getattr(a, "gate_source", "camera") != "camera":
        return "whole", 4, False, 0.0
    if getattr(a, "gate_map_partial", False):
        return "gsc", 2, False, GSC_EDGE_MARGIN_DEG
    if mode not in V2_CORNER_MODES:
        return "whole", 4, False, 0.0
    min_conf = (int(params.get("DET_V2_FILTER_MIN_CONFIRMED", live=True))
                if bool(params.get("DET_V2_LOCALIZE_FILTER", live=True)) else 4)
    return "v2", min_conf, bool(params.get("DET_V2_RING_SPAN", live=True)), V2_CORNER_BORDER_MARGIN_PX


def blind_start(a, cam=None, gates=None, step_m=0.01):
    """How long TAKEOFF and HOVER fly with no map opening the run's detector can range-fit in the picture (blind_rule,
    openings_in_frame), from the start box (nose north, level) climbing at --climb-mps to --hover-alt and holding --hover-s
    there: (blind_s, look_m, detail). `look_m` is the highest climb from which every lower one still sees a fittable
    opening; `detail` names what is seen at the pad and at the hover, and the rule. The lens is --pad-camera-height above
    the floor on the pad and rises with the climb (the lever arm's forward 0.12 m taken; nominal, the start box's own
    origin). The fusion's lost timer counts from the last fix, so a blind start longer than --gate-lost-s lands in TAKEOFF
    or HOVER.

    THE RULE (2026-11-21). Until then every run was judged on a WHOLE opening, the simulator's corner camera's rule: a 25 deg
    up camera at the 1.39 m hover then reads 8.8 s blind. V3 on Gazebo's rendered pictures (25 deg, hover 1.39 m) ranged gate
    1 the whole way up and through the hover from the top 2+2 strip (v2+pnp+trusted+mixed, 7.3 m), worst gap 0.034 s, so a
    v2 camera run is judged on v2_fittable instead. The start needs only a detection the fusion accepts (any accepted row
    resets the lost timer: map_fusion.cpp t_last_accepted; Neel 2026-11-21, "It should just be a detection for it to start"):
    with GSC on (ml_gsc, the default; v3_gsc) gate 1 is found from its top bar alone (gsc_findable, GSC_EDGE_MARGIN_DEG), so the 25 deg
    camera sees it to 2.0 m of climb."""
    import camera_model
    import map_fusion
    import params
    if cam is None:
        cam = camera_field()
        # the run file's planned mount (camera_tilt_planned_deg), not the calibration's: the start is judged for the camera the
        # run will fly (Neel 2026-11-21, "Switch it to ... the [run file]. That's a run parameter"); the pad refuses the takeoff
        # when the measured tilt is further than --pad-tilt-tol-deg from it. No planned tilt: the calibration's, as before.
        if getattr(a, "camera_tilt_planned_deg", None) is not None:
            cam = dict(cam, tilt=math.radians(float(a.camera_tilt_planned_deg)), tilt_from="camera_tilt_planned_deg")
    if gates is None:                    # the run's course's map (seqlib/course.py; PQ1: the survey, as before)
        cf = getattr(a, "course_files", None)
        gates = map_fusion.load_map(cf["map"]) if cf else map_fusion.load_map()
    from seqlib.consts import GATE_OPENING_HALF_M, GATE_RING_HALF_M
    far = float(params.get("LOC_MAX_RANGE_M", live=True))
    rule, min_conf, ring_span, margin = blind_rule(a)
    # the margin is px of the frames the detector runs on (--gate-tap-width, 0: the full width); the field's fx is its own
    tap = int(getattr(a, "gate_tap_width", 0) or 0)
    margin_cam = (margin * (float(cam["width"]) / tap if tap > 0 and cam.get("width") else 1.0)) if rule == "v2" else 0.0
    h0 = float(a.pad_camera_height or 0.0)
    off = np.asarray(camera_model.CAM_OFFSET_BODY, float)
    zs = np.arange(0.0, float(a.hover_alt) + 0.5 * step_m, step_m)
    seen = [openings_in_frame((off[0], off[1], -(h0 + z)), gates, cam, GATE_OPENING_HALF_M, far, rule=rule,
                              min_corners=min_conf, ring_span=ring_span, margin_px=margin_cam, outer_half_m=GATE_RING_HALF_M,
                              margin_deg=margin if rule == "gsc" else 0.0)
            for z in zs]
    vis = np.array([bool(x) for x in seen])
    blind_climb = float((~vis).sum()) * step_m / max(float(a.climb_mps), 1e-3)
    blind_s = blind_climb + (float(a.hover_s) if not vis[-1] else 0.0)
    k = int(np.argmin(vis)) if not vis.all() else len(vis)
    look_m = float(zs[k - 1]) if k > 0 else 0.0
    if rule == "gsc":
        what = "GSC, one side of the ring (its 2 outer corners) %g deg in" % margin
    elif rule == "v2":
        what = "v2 corners, %d or more of the 8 at %g px in%s" % (max(4, min_conf), margin,
                                                                  ", 3 of one ring" if ring_span else "")
    else:
        what = "the whole opening"
    detail = (f"from the pad: {'+'.join(seen[0]) or 'nothing'}; at --hover-alt {a.hover_alt:g} m: "
              f"{'+'.join(seen[-1]) or 'nothing'} (the camera {math.degrees(cam['tilt']):+.1f} deg up, {cam.get('tilt_from', 'the calibration')}; fittable: {what})")
    return blind_s, look_m, detail


def circle_gate_view(circle, p_gate_ne, dz_up, cam, window, inner_half_m, outer_half_m):
    """Whether the gate stays usable from every point of the circle: its opening (half
    side `inner_half_m`) inside the camera's field `cam` (camera_field) horizontally and
    vertically, and its range inside the detector's `window` (min, max). `dz_up` is the
    lap's height above the opening centre. Returns (ok, why, d): `why` names the first
    thing that fails (or is ''), `d` the numbers for the log -- range and azimuth
    extremes, the fraction of the lap with the WHOLE ring (half side `outer_half_m`)
    in frame, which is where the outer/inner square fits run; elsewhere the opening
    fit and the partial fit carry it. The hover_controller.circle_landmark_view
    geometry, one point per degree."""
    import hover_controller as hc
    v = hc.circle_landmark_view(circle, p_gate_ne)
    r_h, az = v["range_h"], v["az"]
    r3 = np.hypot(r_h, dz_up)
    # the opening's edges: left/right of the azimuth, above/below the centre, as seen
    # from each point (the half side over the range, small-angle exact enough at 3 m+)
    half_az_in = np.arctan2(inner_half_m, r_h)
    el_top_in = np.arctan2(inner_half_m - dz_up, r_h) - cam["tilt"]
    el_bot_in = np.arctan2(-inner_half_m - dz_up, r_h) - cam["tilt"]
    in_az = ((az - half_az_in) >= cam["az_min"]) & ((az + half_az_in) <= cam["az_max"])
    in_el = (el_bot_in >= cam["el_min"]) & (el_top_in <= cam["el_max"])
    in_rng = (r3 >= window[0]) & (r3 <= window[1])
    half_az_out = np.arctan2(outer_half_m, r_h)
    ring = (((az - half_az_out) >= cam["az_min"]) & ((az + half_az_out) <= cam["az_max"])
            & ((np.arctan2(-outer_half_m - dz_up, r_h) - cam["tilt"]) >= cam["el_min"])
            & ((np.arctan2(outer_half_m - dz_up, r_h) - cam["tilt"]) <= cam["el_max"]))
    d = {"r_min": float(r3.min()), "r_max": float(r3.max()), "az_min_deg": math.degrees(az.min()),
         "az_max_deg": math.degrees(az.max()), "el_top_deg": math.degrees(el_top_in.max()),
         "el_bot_deg": math.degrees(el_bot_in.min()), "ring_frac": float(ring.mean()),
         "opening_frac": float((in_az & in_el).mean())}
    why = ""
    if not in_rng.all():
        k = int(np.argmin(in_rng))
        why = (f"range {r3[k]:.1f} m at {math.degrees((v['theta'][k] - circle.theta0) * circle.dir) % 360:.0f} deg "
               f"round the lap is outside the detector's window {window[0]:.1f}-{window[1]:.1f} m")
    elif not in_az.all():
        k = int(np.argmax(np.abs(az) + half_az_in))
        why = (f"the opening leaves the frame sideways: azimuth {math.degrees(az[k]):+.0f} deg off the nose "
               f"(+-{math.degrees(half_az_in[k]):.0f} for its width) against the camera's "
               f"{math.degrees(cam['az_min']):+.0f}..{math.degrees(cam['az_max']):+.0f}")
    elif not in_el.all():
        k = int(np.argmin(np.minimum(el_bot_in - cam["el_min"], cam["el_max"] - el_top_in)))
        why = (f"the opening leaves the frame vertically: {math.degrees(el_bot_in[k]):+.0f}..{math.degrees(el_top_in[k]):+.0f} deg "
               f"off the optical axis at {r_h[k]:.1f} m against the camera's {math.degrees(cam['el_min']):+.0f}.."
               f"{math.degrees(cam['el_max']):+.0f} ({dz_up:+.2f} m above the centre)")
    return why == "", why, d


class ImuAxes:
    """Signed permutation from the FC board frame to forward-right-down.

    Spec "x,-y,-z" means FRD.x = +board.x, FRD.y = -board.y, FRD.z = -board.z.
    """

    def __init__(self, spec):
        self.spec = spec
        cols = []
        for tok in spec.split(","):
            tok = tok.strip().lower()
            sign = -1.0 if tok.startswith("-") else 1.0
            axis = "xyz".index(tok.lstrip("+-"))
            cols.append((axis, sign))
        if len(cols) != 3 or len({a for a, _ in cols}) != 3:
            raise ValueError(f"--imu-axes {spec!r}: need a signed permutation of x,y,z")
        m = np.zeros((3, 3))
        for row, (axis, sign) in enumerate(cols):
            m[row, axis] = sign
        self.m = m
        if abs(np.linalg.det(m) - 1.0) > 1e-9:
            raise ValueError(f"--imu-axes {spec!r} is a reflection (det -1), not a rotation")

    def to_frd(self, v):
        return self.m @ np.asarray(v, float)
