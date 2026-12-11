"""Single source of truth for the camera model: the MEASURED intrinsics from
calibrate_camera.py (`camera_intrinsics.json`), with the old sim pinhole as
the fallback.

WHY THIS MODULE EXISTS (and is numpy-only, no cv2):
the intrinsics used to be a literal `FX = 320.0` repeated in gate_detector.py,
corner_fusion.py and r1_controller.py -- three "LOCKED, mirror of
gate_detector" copies that could not follow a calibration file. The two
consumers outside the detector deliberately do NOT import gate_detector (it
drags in cv2 on paths that are otherwise cv2-free), so the shared model had to
live somewhere lighter than the detector. Everything here is stdlib + numpy.

WHAT CHANGED WITH THE REAL CAMERA: the sim camera was an ideal pinhole at
640x360 with fx=fy=320 from a nominal 90 deg HFoV and NO lens distortion. The
physical camera is a different focal length, a different resolution, an
off-centre principal point, and it distorts. Every pixel->ray and size->range
conversion downstream depends on those numbers, so they are loaded once, here,
and imported everywhere else.

The loaded intrinsics belong to the calibration's own image size. Frames MUST
be fed at that resolution -- or, if they are uniformly rescaled first, set
DET_CALIB_FRAME_W to the width actually being fed and the intrinsics scale with
it (distortion coefficients are defined on NORMALIZED coordinates, so they are
scale-invariant and are never touched).

The parameters (flight_client/params.yaml; never environment variables):

    DET_CALIB false         ignore the file, keep the sim pinhole
    AIGP_DRONE <name>       which drone's calibration to load (bilbo, frodo, gollum); unset -> the board's ~/.drone_name;
                            neither -> an error naming both (no default drone)
    DET_CALIB_JSON <path>   load this calibration file, whatever the drone
    DET_CALIB_FRAME_W <px>  scale the intrinsics to frames of this width
    DET_CAMERA_TILT_DEG <deg>  override the calibration file's camera_tilt_deg
    VIS_CAM_OFFSET_M x,y,z  override the calibration file's camera_offset_body_m

CAMERA_TILT_DEG/CAMERA_TILT_RAD is the body->camera mounting tilt (up-positive).
It is NOT an intrinsic (it does not come from the ChArUco solve), but it lives
in the same JSON, under `camera_tilt_deg`, since it is a property of the same
physical mount and calibrate_camera.py writes both. It is the camera's pitch
RELATIVE TO THE IMU's body frame, not to the airframe: Bilbo's read 0.0 from the
physical mount and measured -3.0 deg from two flights (calibration/README.md
row 9), so a drone's number comes from its own flight past two gates, never
from the mount. The sim pinhole (DET_CALIB=0) keeps SIM_CAMERA_TILT_DEG.

CAM_OFFSET_BODY is the camera's LEVER ARM: the position of the camera (the image
sensor) relative to the CG, in the body frame (x forward, y right, z down,
metres), from the same JSON under `camera_offset_body_m`. Tape-measured on the
airframe 2026-09-17: (0.12, 0.02, 0.013) m, the camera 12 cm ahead of the CG,
2 cm right of it and 1.3 cm below. A PnP fix is the gate relative to the
CAMERA; the estimator's position is the body origin, so every camera-frame
POSITION is rotated by the tilt and then has this vector added
(gate_detector._camera_pos_to_body); directions (normals, bearing rays) are only
rotated. Absent from the file, or with DET_CALIB=0, it is zero -- the old
"camera at the body origin" assumption, byte-identical. Two decisions
(2026-09-17) go with the number: the IMU is taken to be at the CG, so the body
origin the estimator carries is the CG the arm was measured from; and the
sensor-to-lens offset (the pinhole is a few mm ahead of the sensor) is
neglected (METHOD 4.2, 5.2 "Extrinsics").
"""

# PER DRONE: every drone has its own camera, lens and mount, so the file lives at
# calibration/<drone>/camera_intrinsics.json (repo root), never shared. The drone
# is AIGP_DRONE, else ~/.drone_name (written on each Jetson by
# `sync-drone.sh DRONE name`). With neither, import raises (drone_identity.DroneNotNamed,
# naming both); a drone with no calibration file raises too (CalibrationMissing): never
# another drone's file, never a silent sim pinhole (DET_CALIB false asks for that).
# The drone, where its name came from, the file and its sha256 are DRONE, DRONE_SOURCE,
# CALIB_PATH, CALIB_SHA256 (provenance(): what the bundle's launch_settings records).
#
# NOTE: this module is camera_MODEL.py, next to camera_INTRINSICS.json -- the
# calibration data it loads. The names are deliberately different so an import
# and a data file are never mistaken for each other.

import json
import math
import os
import sys

import numpy as np

import params

# --------------------------------------------------------------------------
# SIM FALLBACK -- the pre-calibration constants, kept verbatim so DET_CALIB=0
# (and a missing calibration file) reproduce the old behaviour exactly.
# --------------------------------------------------------------------------
SIM_IMG_W, SIM_IMG_H = 640, 360
SIM_CAMERA_H_FOV = math.radians(45.0)   # half HFoV (full 90 deg, from drone_env.py)
SIM_FX = SIM_IMG_W / (2.0 * math.tan(SIM_CAMERA_H_FOV))   # = 320.0
SIM_FY = SIM_FX                                            # = 320.0, empirically verified
SIM_CX, SIM_CY = SIM_IMG_W / 2.0, SIM_IMG_H / 2.0
SIM_CAMERA_TILT_DEG = 1.45   # pre-calibration DET_CAMERA_TILT_DEG default, kept
                             # verbatim so DET_CALIB=0 stays byte-identical

DET_CALIB = params.get('DET_CALIB')
DET_CALIB_FRAME_W = params.get('DET_CALIB_FRAME_W')

# The drone and its calibration file are resolved by drone_identity (the AIGP_DRONE parameter, else ~/.drone_name; neither: a hard
# error naming both, never another drone's file). DEFAULT_DRONE ('bilbo') was removed 2026-11-17.
import drone_identity                                              # noqa: E402

CALIB_ROOT = drone_identity.CALIB_ROOT
_CALIB_NAMES = drone_identity.CALIB_NAMES

DRONE = None                # the drone named (None: DET_CALIB false, or DET_CALIB_JSON given with no drone named)
DRONE_SOURCE = None         # where the name came from: "param AIGP_DRONE (...)" or "file ~/.drone_name"
CALIB_PATH = None           # the calibration file in force (None: the sim pinhole, DET_CALIB false)
CALIB_PATH_SOURCE = None    # "param DET_CALIB_JSON" | "calibration/<drone>/ by the drone's name"
CALIB_SHA256 = None


def drone_name():
    """the drone named by the AIGP_DRONE parameter, else ~/.drone_name; None when neither (lower-case)"""
    return drone_identity.lookup()[0]


def _default_calib_path(drone):
    return drone_identity.calibration_path(drone, CALIB_ROOT)


def provenance():
    """what this process resolved, for the run's record: drone + where the name came from, the calibration file and its sha256"""
    return dict(drone=DRONE, drone_source=DRONE_SOURCE, det_calib=bool(DET_CALIB), calibration_path=CALIB_PATH,
                calibration_source=CALIB_PATH_SOURCE, calibration_sha256=CALIB_SHA256)


DET_CALIB_JSON = None
if DET_CALIB:
    if params.get('DET_CALIB_JSON'):
        DET_CALIB_JSON, CALIB_PATH_SOURCE = params.get('DET_CALIB_JSON'), "param DET_CALIB_JSON"
        DRONE, DRONE_SOURCE = drone_identity.lookup()          # informational: the file is named, the drone need not be
        if not os.path.isfile(DET_CALIB_JSON):
            raise drone_identity.CalibrationMissing("camera_model: DET_CALIB_JSON %s is not a file" % DET_CALIB_JSON)
    else:
        DRONE, DRONE_SOURCE = drone_identity.resolve(who="camera_model")
        DET_CALIB_JSON = _default_calib_path(DRONE)
        CALIB_PATH_SOURCE = "calibration/%s/ (the drone's name)" % DRONE
    CALIB_PATH = os.path.abspath(DET_CALIB_JSON)
    CALIB_SHA256 = drone_identity.sha256(CALIB_PATH)
else:
    DET_CALIB_JSON = params.get('DET_CALIB_JSON')              # the sim pinhole is in force: no file is read
    DRONE, DRONE_SOURCE = drone_identity.lookup()


def parse_cam_offset(spec):
    """'x,y,z' (body fwd/right/down, metres; a JSON list does too) -> np.array[3].
    Empty/invalid -> zeros (fail-safe to the "camera at the body origin"
    baseline), never raises."""
    try:
        if isinstance(spec, (list, tuple, np.ndarray)):
            parts = list(spec)
        else:
            parts = [p for p in str(spec).replace(';', ',').split(',') if p.strip()]
        if len(parts) != 3:
            return np.zeros(3)
        out = np.array([float(p) for p in parts], dtype=float)
        return out if np.all(np.isfinite(out)) else np.zeros(3)
    except (TypeError, ValueError):
        return np.zeros(3)


def load_calibration(path):
    """calibrate_camera.py's JSON -> (fx, fy, cx, cy, w, h, dist[1xN], tilt_deg
    or None, offset_body[3] or None), or None when the file is
    absent/unreadable/malformed (caller keeps the sim pinhole). Never raises: a
    bad calibration file must not take the flight client down at import."""
    try:
        with open(path, 'r') as fh:
            cal = json.load(fh)
        K = np.asarray(cal['camera_matrix'], dtype=float).reshape(3, 3)
        w, h = int(cal['image_width']), int(cal['image_height'])
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        if not (fx > 0.0 and fy > 0.0 and w > 0 and h > 0):
            return None
        dist = np.asarray(cal.get('distortion_coefficients') or [],
                          dtype=float).reshape(1, -1)
        if dist.size == 0:
            dist = np.zeros((1, 5))
        tilt_deg = cal.get('camera_tilt_deg')
        tilt_deg = float(tilt_deg) if tilt_deg is not None else None
        offset = cal.get('camera_offset_body_m')
        offset = parse_cam_offset(offset) if offset is not None else None
        return float(fx), float(fy), float(cx), float(cy), w, h, dist, tilt_deg, offset
    except (OSError, ValueError, KeyError, TypeError):
        return None


FX, FY = SIM_FX, SIM_FY
CX, CY = SIM_CX, SIM_CY
IMG_W, IMG_H = SIM_IMG_W, SIM_IMG_H
DIST_COEFFS = np.zeros((1, 5))   # an ideal pinhole has none
CALIB_SOURCE = None              # diagnostics: which file the intrinsics came from
CAMERA_TILT_DEG = SIM_CAMERA_TILT_DEG
CAM_OFFSET_BODY = np.zeros(3)    # the sim camera sat at the body origin

_cal = load_calibration(DET_CALIB_JSON) if DET_CALIB else None
if DET_CALIB and _cal is None:
    raise drone_identity.CalibrationMissing(
        "camera_model: %s is not a usable camera calibration (camera_matrix, image_width/height); calibrate this drone's camera "
        "(calibration/README.md). The sim pinhole is never a silent fallback: DET_CALIB false asks for it" % DET_CALIB_JSON)
FRAME_SCALE = 1.0      # working frame width / the calibration's native width (DET_CALIB_FRAME_W)
if _cal is not None:
    FX, FY, CX, CY, IMG_W, IMG_H, DIST_COEFFS, _tilt_deg, _offset = _cal
    if DET_CALIB_FRAME_W > 0.0 and IMG_W > 0:
        # Frames are rescaled before they reach the detector: fx/fy/cx/cy scale
        # with the image, the distortion coefficients (normalized coords) do not.
        _s = DET_CALIB_FRAME_W / float(IMG_W)
        FX, FY, CX, CY = FX * _s, FY * _s, CX * _s, CY * _s
        IMG_W, IMG_H = int(round(IMG_W * _s)), int(round(IMG_H * _s))
        FRAME_SCALE = _s
    CALIB_SOURCE = DET_CALIB_JSON
    if _tilt_deg is not None:
        CAMERA_TILT_DEG = _tilt_deg
    if _offset is not None:
        CAM_OFFSET_BODY = _offset

# DET_CAMERA_TILT_DEG always wins, even over a loaded calibration: an explicit
# override for a bench test or an unmeasured mount, same convention as the
# other DET_CALIB_* knobs above.
if params.get('DET_CAMERA_TILT_DEG') is not None:
    CAMERA_TILT_DEG = float(params.get('DET_CAMERA_TILT_DEG'))

CAMERA_TILT_RAD = math.radians(CAMERA_TILT_DEG)

# The lens's height above the floor with the drone resting on the pad (tape, on its
# pool noodles): what map_fusion.pad_pitch measures the pitch against (METHOD 5.4).
# None when the drone has no measurement.
PAD_CAMERA_HEIGHT_M = None
if _cal is not None:
    with open(DET_CALIB_JSON) as _fh:
        PAD_CAMERA_HEIGHT_M = json.load(_fh).get('pad_camera_height_m')

# VIS_CAM_OFFSET_M likewise wins over the file (the historical knob, from before
# the lever arm was measured; `0,0,0` puts the camera back at the body origin
# for an A/B). Metres, body forward/right/down.
if params.get('VIS_CAM_OFFSET_M') is not None:
    CAM_OFFSET_BODY = parse_cam_offset(params.get('VIS_CAM_OFFSET_M'))

CAM_OFFSET_ACTIVE = bool(np.any(CAM_OFFSET_BODY != 0.0))

# Half horizontal FOV implied by the intrinsics actually in force.
CAMERA_H_FOV = math.atan2(CX, FX)
CAMERA_MATRIX = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
DIST_ACTIVE = bool(np.any(DIST_COEFFS))
_d = np.asarray(DIST_COEFFS, dtype=np.float64).reshape(-1)
_DIST8 = np.pad(_d, (0, max(0, 8 - _d.size)))[:8]       # k1 k2 p1 p2 k3 k4 k5 k6, once: distort_norm is hot


def distort_norm(xy_norm):
    """Ideal NORMALIZED image coords (x=X/Z, y=Y/Z, opencv camera frame) ->
    distorted normalized coords: the forward Brown-Conrady model, i.e. exactly
    what cv2.projectPoints applies (verified to 1e-6 px). Pure numpy, for hot
    projection loops that cannot afford a cv2 call per iteration, and for the
    cv2-free consumers of this module. Identity when no distortion is loaded.

    Supports the 4/5/8-coefficient layouts (k1 k2 p1 p2 [k3 [k4 k5 k6]]);
    higher-order terms beyond those are ignored."""
    xy = np.asarray(xy_norm, dtype=np.float64).reshape(-1, 2)
    if not DIST_ACTIVE:
        return xy
    k1, k2, p1, p2, k3, k4, k5, k6 = _DIST8
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = ((1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3)
              / (1.0 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3))
    out = np.empty_like(xy)
    out[:, 0] = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    out[:, 1] = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return out


def distort_px(uv_ideal):
    """Ideal-pinhole PIXELS -> observed (distorted) pixels, through the K in
    force. The inverse of gate_detector.undistort_px. Identity when no
    distortion is loaded."""
    uv = np.asarray(uv_ideal, dtype=np.float64).reshape(-1, 2)
    if not DIST_ACTIVE:
        return uv
    xy = (uv - np.array([CX, CY])) / np.array([FX, FY])
    return distort_norm(xy) * np.array([FX, FY]) + np.array([CX, CY])
