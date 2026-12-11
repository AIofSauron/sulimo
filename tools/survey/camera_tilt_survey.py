"""Measure the camera's mount tilt, `camera_tilt_deg`, from a video of the ChArUco
board held at known angles.

    python tools/survey/camera_tilt_survey.py tilt.mkv --drone bilbo --angles 0 -10 25 -25 -15
    python tools/survey/camera_tilt_survey.py tilt.mkv --drone bilbo      # list the holds only

THE RECORDING. Level the airframe in pitch and roll, with the leveler on the frame
rather than the camera (or pass its pitch with --airframe-pitch). Hold the board
about a metre in front of the camera, square to it, and tilt it about a horizontal
axis to a few angles read off a protractor against true vertical, holding each
still for a couple of seconds and moving briskly between them. The board angle is
degrees from vertical, positive when the top of the board leans AWAY from the
camera (its face looking up; test_camera_tilt_survey.py renders exactly this and
recovers the camera's pitch). Several angles of both signs, e.g. 0 -10 25 -25 -15,
let the fit below catch a misread angle, and angles of the other sign are refused.

HOW IT WORKS.
  1. Each frame: detect the board, solvePnP with the drone's intrinsics, and take
     the board normal n that faces the camera, in OpenCV's camera frame (x right,
     y down, z along the optical axis).
  2. The board's apparent tilt, its angle as the camera sees it, with the same
     sign as the board angle: beta = atan2(-n_y, -n_z).
  3. Holds: stretches where beta varies by at most --steady-deg (std) over a
     --window-s window, lasting at least --min-hold-s. Neighbouring holds within
     --merge-deg of each other are one hold. The i-th hold gets the i-th angle.
  4. A camera pitched up by t sees every board leaning back t more than it is:
     beta = angle + t, so each hold gives t = beta - angle (median over its
     frames). With the board also turned sideways, exactly
     sin(angle) = rho * sin(beta - t), rho = sqrt(1 - n_x^2); that is what is
     solved, and it differs by under 0.1 deg at the few degrees a hand-held
     board turns.
  5. camera_tilt_deg = mean of t over the holds, minus the airframe's nose-up
     pitch. Up positive, as gate_detector._camera_to_body uses it: the optical
     axis maps to body (cos t, 0, -sin t), z down.
  The fit of beta against the angles should have slope +1 (negative: the angles'
  sign is reversed), and its intercept is the same tilt.

WHAT IT ASSUMES. No camera roll relative to gravity, board angles measured from
true vertical, and intrinsics from this camera at this resolution. The tilt is
measured from the calibrated optical axis, so a principal point off by d px moves
it by about d/fy rad (22 px per degree at fy = 1267); that is also the axis the
gate detector projects through.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

# The printed board: same defaults as calibrate_camera.py.
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH_METERS = 0.036
MARKER_LENGTH_METERS = 0.027
ARUCO_DICT = "DICT_5X5_100"
MIN_CORNERS = 12        # ChArUco corners a frame needs to count
MAX_REPROJ_PX = 1.0     # a pose that reprojects worse than this is a bad detection

# Hold finding (step 3 above). PnP tilt is noisiest with the board nearly face-on:
# a hand-held board there reads 0.2-0.5 deg of std over half a second, so 0.8.
WINDOW_S = 0.5
STEADY_DEG = 0.8
MIN_HOLD_S = 1.0
MERGE_DEG = 2.0

CALIB_ROOT = Path(__file__).resolve().parents[2] / "calibration"
INTRINSICS_NAME = "camera_intrinsics.json"


def build_board(squares_x, squares_y, square_length, marker_length, dict_name):
    if not hasattr(cv2.aruco, dict_name):
        sys.exit(f"unknown ArUco dictionary {dict_name!r}")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    return cv2.aruco.CharucoBoard((squares_x, squares_y), square_length,
                                  marker_length, dictionary)


def load_intrinsics(path):
    """camera_intrinsics.json -> (K, dist, (width, height) or None)."""
    try:
        with open(path) as fh:
            cal = json.load(fh)
        K = np.asarray(cal["camera_matrix"], dtype=float).reshape(3, 3)
        dist = np.asarray(cal.get("distortion_coefficients") or [0.0] * 5,
                          dtype=float).reshape(1, -1)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"could not load intrinsics from {path} ({exc})")
    size = (cal["image_width"], cal["image_height"]) if "image_width" in cal else None
    return K, dist, size


def board_pose(gray, board, detector, K, dist):
    """One frame -> (unit normal of the board facing the camera, rvec, tvec) in
    OpenCV's camera frame, or None if the board is not found well enough."""
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < MIN_CORNERS or len(corners) != len(ids):
        return None
    obj, img = board.matchImagePoints(corners, ids)
    # Not SOLVEPNP_IPPE: unrefined, it flips between the two planar-pose solutions
    # when the board is nearly face-on (-1.6 then +3.2 deg on consecutive frames of
    # a board held still at 0.85 m). The iterative solve matched the better of both
    # LM-refined IPPE solutions to 0.01 deg on every frame of that recording.
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    residual = proj.reshape(-1, 2) - img.reshape(-1, 2)   # (N,1,2) and (N,2) otherwise broadcast
    if np.sqrt(np.mean(np.sum(residual ** 2, axis=1))) > MAX_REPROJ_PX:
        return None
    normal = cv2.Rodrigues(rvec)[0][:, 2]
    if normal @ tvec.ravel() > 0:   # the board's z axis may point either way
        normal = -normal
    return normal, rvec, tvec


def apparent_tilt_deg(normals):
    """The board's tilt as the camera sees it, degrees, positive when its top leans
    away from the camera: atan2(-n_y, -n_z) of the camera-facing normal(s)."""
    n = np.asarray(normals, dtype=float)
    return np.degrees(np.arctan2(-n[..., 1], -n[..., 2]))


def scan_video(path, board, K, dist, image_size, show=False):
    """Every frame's board normal (N x 3, NaN where the board was not found) and
    the video's frame rate."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    detector = cv2.aruco.CharucoDetector(board)
    normals = []
    showing = show
    progress = sys.stderr.isatty()   # detection is 30-80 ms a frame at 1080p
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if image_size and (frame.shape[1], frame.shape[0]) != tuple(image_size):
                sys.exit(f"the video is {frame.shape[1]}x{frame.shape[0]} but the "
                         f"intrinsics are for {image_size[0]}x{image_size[1]}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            pose = board_pose(gray, board, detector, K, dist)
            normals.append(pose[0] if pose else [np.nan] * 3)
            if showing:
                showing = preview(frame, pose, K, dist)
            if progress and len(normals) % 30 == 0:
                print(f"\rscanning frame {len(normals)} of {total}", end="",
                      file=sys.stderr, flush=True)
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
        if progress:
            print("\r" + " " * 40 + "\r", end="", file=sys.stderr, flush=True)
    return np.array(normals, dtype=float).reshape(-1, 3), fps


def preview(frame, pose, K, dist):
    """Draw the pose on the frame and show it at half size; False once q is pressed."""
    if pose:
        normal, rvec, tvec = pose
        cv2.drawFrameAxes(frame, K, dist, rvec, tvec, 0.05)
        text, colour = f"apparent tilt {apparent_tilt_deg(normal):+.2f} deg", (0, 255, 0)
    else:
        text, colour = "board not found", (0, 0, 255)
    cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, colour, 3)
    cv2.imshow("camera tilt survey (q closes)", cv2.resize(frame, None, fx=0.5, fy=0.5))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        cv2.destroyAllWindows()
        return False
    return True


def median_tilt(tilt, start, stop):
    span = tilt[start:stop]
    return float(np.median(span[np.isfinite(span)]))


def find_holds(tilt, fps, window_s=WINDOW_S, steady_deg=STEADY_DEG,
               min_hold_s=MIN_HOLD_S, merge_deg=MERGE_DEG):
    """(start, stop) frame ranges where the board was held still, in time order.
    A frame is steady when the board was found in most of the window around it and
    the apparent tilt there has a standard deviation of at most steady_deg; a run
    of steady frames is a hold, and a missed detection does not end it.
    Neighbouring holds whose median tilts are within merge_deg are merged (a
    wobble, not a new angle), then holds shorter than min_hold_s are dropped (a
    pause while moving)."""
    found = np.isfinite(tilt)
    half = max(1, round(window_s * fps / 2))
    steady = np.zeros(len(tilt), dtype=bool)
    for i in range(len(tilt)):
        lo, hi = max(0, i - half), min(len(tilt), i + half + 1)
        window = tilt[lo:hi][found[lo:hi]]
        steady[i] = len(window) >= 0.6 * (hi - lo) and window.std() <= steady_deg
    edges = np.flatnonzero(np.diff(np.concatenate(([0], steady.astype(int), [0]))))
    holds = []
    for start, stop in zip(edges[::2], edges[1::2]):
        if not found[start:stop].any():
            continue
        if holds and abs(median_tilt(tilt, start, stop)
                         - median_tilt(tilt, *holds[-1])) <= merge_deg:
            holds[-1] = (holds[-1][0], stop)
        else:
            holds.append((start, stop))
    return [(int(s), int(e)) for s, e in holds if (e - s) / fps >= min_hold_s]


def hold_pitch_deg(normals, angle_deg):
    """The camera's pitch above horizontal implied by one hold of the board at
    angle_deg: the median over its frames of beta - asin(sin(angle) / rho),
    rho = sqrt(1 - n_x^2), which is beta - angle for a board square to the camera."""
    n = normals[np.isfinite(normals[:, 0])]
    beta = np.arctan2(-n[:, 1], -n[:, 2])
    rho = np.hypot(n[:, 1], n[:, 2])
    angle = np.arcsin(np.clip(math.sin(math.radians(angle_deg)) / rho, -1.0, 1.0))
    return math.degrees(float(np.median(beta - angle)))


def parse_angles(values):
    """--angles takes spaces or commas: 0 -10 25, or --angles=0,-10,25."""
    try:
        return [float(v) for value in values for v in value.split(",") if v.strip()]
    except ValueError as exc:
        sys.exit(f"--angles: {exc}")


def main(argv=None):
    """Prints the holds and, given --angles, the tilt; returns camera_tilt_deg, or
    None without --angles."""
    drones = sorted(p.name for p in CALIB_ROOT.iterdir() if p.is_dir())
    ap = argparse.ArgumentParser(
        description="Measure camera_tilt_deg from a video of the ChArUco board held "
                    "at known angles. The module docstring has the recording and "
                    "the math.")
    ap.add_argument("video", help="the recording: the board held still at each angle in turn")
    ap.add_argument("--drone",
                    help=f"whose camera: uses calibration/<drone>/{INTRINSICS_NAME}")
    ap.add_argument("--calib", help="intrinsics JSON to use instead of the drone's")
    ap.add_argument("--angles", nargs="+", metavar="DEG",
                    help="each hold's board angle, in the order held: degrees from "
                         "vertical, positive when the top leans away from the camera. "
                         "Without it, only the holds are listed")
    ap.add_argument("--airframe-pitch", type=float, default=0.0, metavar="DEG",
                    help="the airframe's pitch during the recording, nose up positive "
                         "(default 0, level). Betaflight's pitch is nose-down "
                         "positive: negate it")
    ap.add_argument("--window-s", type=float, default=WINDOW_S,
                    help=f"steadiness window, s (default {WINDOW_S})")
    ap.add_argument("--steady-deg", type=float, default=STEADY_DEG,
                    help="largest std of the apparent tilt over the window for a "
                         f"steady frame, deg (default {STEADY_DEG})")
    ap.add_argument("--min-hold-s", type=float, default=MIN_HOLD_S,
                    help=f"shortest hold, s (default {MIN_HOLD_S})")
    ap.add_argument("--merge-deg", type=float, default=MERGE_DEG,
                    help="neighbouring holds this close in apparent tilt are one "
                         f"hold, deg (default {MERGE_DEG})")
    ap.add_argument("--show", action="store_true",
                    help="play the video with the detected pose while scanning (q closes it)")
    ap.add_argument("--squares-x", type=int, default=SQUARES_X)
    ap.add_argument("--squares-y", type=int, default=SQUARES_Y)
    ap.add_argument("--square-length", type=float, default=SQUARE_LENGTH_METERS)
    ap.add_argument("--marker-length", type=float, default=MARKER_LENGTH_METERS)
    ap.add_argument("--dict", dest="aruco_dict", default=ARUCO_DICT)
    args = ap.parse_args(argv)

    if args.calib:
        calib, calib_name = Path(args.calib), args.calib
    elif args.drone:
        calib = CALIB_ROOT / args.drone / INTRINSICS_NAME
        calib_name = f"calibration/{args.drone}/{INTRINSICS_NAME}"
        if not calib.is_file():
            sys.exit(f"no {calib_name}: calibrate the camera first (./cal {args.drone} --only camera); the drones are {', '.join(drones)}")
    else:
        sys.exit(f"name the drone: --drone {{{','.join(drones)}}} (or --calib PATH)")
    angles = parse_angles(args.angles) if args.angles else None

    K, dist, size = load_intrinsics(calib)
    board = build_board(args.squares_x, args.squares_y, args.square_length,
                        args.marker_length, args.aruco_dict)
    normals, fps = scan_video(args.video, board, K, dist, size, args.show)
    tilt = apparent_tilt_deg(normals)
    found = np.isfinite(tilt)
    print(f"video       {args.video}: {len(tilt)} frames at {fps:.1f} fps")
    print(f"intrinsics  {calib_name}")
    print(f"board       found in {found.sum()} of {len(tilt)} frames")

    holds = find_holds(tilt, fps, args.window_s, args.steady_deg,
                       args.min_hold_s, args.merge_deg)
    if not holds:
        sys.exit(f"no holds found: hold the board still for at least {args.min_hold_s} s "
                 f"(--min-hold-s); a shaky hand may need a larger --steady-deg "
                 f"(now {args.steady_deg})")
    rows = []
    for start, stop in holds:
        span = tilt[start:stop][found[start:stop]]
        rows.append((start / fps, (stop - 1) / fps, len(span),
                     float(np.median(span)), float(span.std())))

    print(f"\n{len(holds)} holds (degrees; apparent = the board's tilt as the camera "
          f"sees it, spread = its std over the hold)")
    if angles is None or len(angles) != len(holds):
        print(f"{'hold':>4}  {'time (s)':>13}  {'frames':>6}  {'apparent':>8}  {'spread':>6}")
        for i, (t0, t1, n, apparent, spread) in enumerate(rows, 1):
            print(f"{i:>4}  {t0:>5.1f} - {t1:>5.1f}  {n:>6}  {apparent:>+8.2f}  {spread:>6.2f}")
        if angles is None:
            print("\nfor the tilt, give each hold's board angle in order: --angles "
                  + " ".join(f"A{i}" for i in range(1, len(holds) + 1)))
            return None
        sys.exit(f"found {len(holds)} holds but --angles has {len(angles)} values. A hold "
                 f"shorter than --min-hold-s is dropped and neighbouring holds within "
                 f"--merge-deg are merged; a shaky hand may need a larger --steady-deg")

    pitches = [hold_pitch_deg(normals[s:e], a) for (s, e), a in zip(holds, angles)]
    print(f"{'hold':>4}  {'time (s)':>13}  {'frames':>6}  {'board':>6}  {'apparent':>8}  "
          f"{'spread':>6}  {'camera pitch':>12}")
    for i, ((t0, t1, n, apparent, spread), angle, p) in enumerate(zip(rows, angles, pitches), 1):
        print(f"{i:>4}  {t0:>5.1f} - {t1:>5.1f}  {n:>6}  {angle:>+6.1f}  {apparent:>+8.2f}  "
              f"{spread:>6.2f}  {p:>+12.2f}")

    if len(set(angles)) > 1:
        slope, intercept = np.polyfit(angles, [r[3] for r in rows], 1)
        print(f"\nfit: apparent = {slope:+.3f} * board {intercept:+.2f}  (slope should be +1)")
        if slope < 0:
            sys.exit("the apparent tilt falls as the board angle rises, so the angles' sign "
                     "is reversed: positive must mean the top of the board leans AWAY from "
                     "the camera. Negate them.")
        if abs(slope - 1.0) > 0.15:
            print("WARNING: slope far from +1. Check the angles are in the order held, "
                  "measured from true vertical, and that the board tilted about a "
                  "horizontal axis.")

    pitch = float(np.mean(pitches))
    spread = (f"std {np.std(pitches, ddof=1):.2f} over {len(pitches)} holds"
              if len(pitches) > 1 else "one hold, so no check on the rig")
    camera_tilt_deg = pitch - args.airframe_pitch
    print(f"\ncamera pitch above horizontal  {pitch:+.2f} deg  ({spread})")
    print(f"airframe pitch, nose up        {args.airframe_pitch:+.2f} deg")
    print(f"camera_tilt_deg = {camera_tilt_deg:+.2f}  (up positive, relative to the airframe)")
    return camera_tilt_deg


if __name__ == "__main__":
    main()
