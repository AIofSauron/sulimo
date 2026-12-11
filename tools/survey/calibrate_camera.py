import argparse
import atexit
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 1. DEFAULT BOARD PARAMETERS -- these are just defaults now; every one of
#    them can be overridden on the command line (see --help), e.g.
#    python calibrate_camera.py --squares-x 7 --squares-y 5 --dict DICT_4X4_50
# ---------------------------------------------------------------------------
SQUARES_X = 7
SQUARES_Y = 5
SQUARE_LENGTH_METERS = 0.036   # e.g., 40mm
MARKER_LENGTH_METERS = 0.027   # e.g., 20mm
ARUCO_DICT = "DICT_5X5_100"    # cv2.aruco dictionary name -- change if you
                               # generated the board with a different dict
# Per drone: calibration/<drone>/camera_intrinsics.json at the repo root, which is
# where flight_client/camera_model.py looks for the drone it runs on.
CALIB_ROOT = Path(__file__).resolve().parents[2] / "calibration"
OUTPUT_NAME = "camera_intrinsics.json"
# The MOUNT is NOT solved by this script -- ChArUco calibration gives
# intrinsics, not the camera's angle or place in the airframe. Both live in the
# same JSON because they belong to the same physical mount:
#   camera_tilt_deg       up-positive, degrees; --camera-tilt, else the value
#                         already in the drone's file, else the 20 deg
#                         placeholder (the Virtual Qualifier spec's sim camera,
#                         VADR-TS-003 Sec3.8) until the mount is measured
#   camera_offset_body_m  the camera's lever arm from the CG, body frame
#                         (x fwd, y right, z down, metres); --camera-offset,
#                         else the value already in the file, else absent
#                         (camera_model then takes zero). Tape-measured
#                         2026-09-17: 0.12,0.02,0.013 on both drones.
# A re-calibration must not lose either: an existing file's mount fields are
# carried over unless given on the command line.
CAMERA_TILT_DEG = 0.0
MIN_CORNERS = 12              # minimum ChArUco corners for a frame/image to count
FRAME_STEP = 5               # video mode: only look at every Nth decoded frame
MAX_FRAMES = 60               # video mode: stop after this many usable frames (0 = unlimited)
DRONE_ARGUS_PROPS = ("exposuretimerange='2000000 2000000' gainrange='1 16' "
                     "ispdigitalgainrange='1 4' aeantibanding=0 tnr-mode=0 ee-mode=0")
LIVE_WINDOW = "Live ChArUco Calibration"

####Commands
##record a video of the charuco board with the drone's camera, then run this script to calibrate the camera intrinsics.
#python ~/target/sysid_logger.py --duration 60 --name charuco 
##start the calibration script, and follow the on-screen instructions to capture frames from the live webcam or from a video file or folder of images.
#python tools\survey\calibrate_camera.py --drone frodo --video mkv\camera.mkv
#python tools\survey\calibrate_camera.py --drone gollum --video mkv\camera.mkv
# On a Jetson with a display, use the drone's camera directly:
#python tools/survey/calibrate_camera.py --drone gollum --drone-camera
# From a laptop, stream the drone camera over SSH:
#python tools/survey/calibrate_camera.py --drone frodo --remote-host frodo-wifi


def build_board(squares_x, squares_y, square_length, marker_length, dict_name):
    if not hasattr(cv2.aruco, dict_name):
        known = sorted(n for n in dir(cv2.aruco) if n.startswith("DICT_"))
        sys.exit(f"unknown ArUco dictionary {dict_name!r}. Known: {', '.join(known)}")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
    return cv2.aruco.CharucoBoard(
        (squares_x, squares_y), square_length, marker_length, dictionary)


# ---------------------------------------------------------------------------
# 2. LIVE CAMERA STREAM & CORNER EXTRACTION
# ---------------------------------------------------------------------------
def console_input_restorer():
    """Return a call that puts the Windows console's input mode back as it is now.

    Git for Windows' ssh (the `ssh` found under Git Bash, so under ./cal) switches the console to raw input
    while it streams, and killing it leaves it that way: no echo, and no later input() ever completes
    (measured 2026-12-10: mode 0x00e7 -> 0x02e8). A no-op elsewhere, or with no console."""
    if os.name != "nt":
        return lambda: None
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    # GENERIC_READ | GENERIC_WRITE, shared read/write, OPEN_EXISTING
    handle = kernel32.CreateFileW("CONIN$", 0xC0000000, 3, None, 3, 0, None)
    mode = wintypes.DWORD()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
        return lambda: None
    return lambda: kernel32.SetConsoleMode(handle, mode.value)


class RemoteJpegCamera:
    """OpenCV-compatible capture reading JPEG frames from a Jetson over SSH."""

    def __init__(self, host, width, height, fps, sensor_id, flip, argus_props):
        pipeline = (
            f"nvarguscamerasrc sensor-id={sensor_id} {argus_props} ! "
            f"'video/x-raw(memory:NVMM),width={width},height={height},"
            f"framerate={fps}/1,format=NV12' ! "
            f"nvvidconv flip-method={flip} ! video/x-raw,format=I420 ! "
            "jpegenc quality=85 ! fdsink fd=1 sync=false"
        )
        # Passed as one argument, not split into words: splitting breaks the
        # quoted ranges inside argus_props (e.g. exposuretimerange='..  ..')
        # apart before ssh forwards them, so the remote shell sees them
        # unquoted. The caps string is quoted too (unlike the identical caps
        # string in the other, non-remote pipelines below, which GStreamer
        # parses directly): here it crosses a real shell on the remote end,
        # and "(" in "video/x-raw(memory:NVMM)" is a shell metacharacter.
        command = ["ssh", "-T", host, "gst-launch-1.0", "-q", pipeline]
        print(f"streaming drone camera from {host}: {width}x{height}@{fps} via SSH")
        self.restore_console = console_input_restorer()
        atexit.register(self.restore_console)      # an exception or Ctrl-C skips release()
        self.process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=None, bufsize=0)
        self.buffer = bytearray()

    def isOpened(self):
        return self.process.poll() is None

    def read(self):
        while self.process.poll() is None:
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                break
            self.buffer.extend(chunk)
            start = self.buffer.find(b"\xff\xd8")
            if start < 0:
                self.buffer[:] = self.buffer[-1:]
                continue
            if start:
                del self.buffer[:start]
            end = self.buffer.find(b"\xff\xd9", 2)
            if end < 0:
                continue
            jpeg = bytes(self.buffer[:end + 2])
            del self.buffer[:end + 2]
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                return True, frame
        return False, None

    def release(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()
        self.restore_console()                     # after ssh is gone, or it can set the mode again


def open_live_camera(camera_source, drone_camera, width, height, fps, sensor_id,
                     flip, argus_props, remote_host=None):
    """Open the selected live source.

    The ordinary source is deliberately still OpenCV's camera 0, so this keeps
    the laptop-webcam workflow working.  ``--drone-camera`` selects the
    Jetson's Argus pipeline and therefore shows the same ISP-processed image
    that the drone logger records.  ``--camera-source gst:...`` is available
    for another local GStreamer stream without making the calibration tool
    know about that stream's transport.
    """
    backend = 0
    if remote_host:
        return RemoteJpegCamera(remote_host, width, height, fps, sensor_id,
                                flip, argus_props)
    if drone_camera:
        pipeline = (
            f"nvarguscamerasrc sensor-id={sensor_id} {argus_props} ! "
            f"video/x-raw(memory:NVMM),width={width},height={height},"
            f"framerate={fps}/1,format=NV12 ! "
            f"nvvidconv flip-method={flip} ! "
            "video/x-raw(memory:NVMM),format=BGRx ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false"
        )
        print(f"opening drone camera: {width}x{height}@{fps} via Argus")
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
    else:
        source = "0" if camera_source is None else str(camera_source)
        if source.startswith("gst:"):
            pipeline = source[4:]
            print("opening GStreamer camera source")
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        else:
            try:
                source = int(source)
            except ValueError:
                pass
            print(f"opening camera source: {source}")
            cap = cv2.VideoCapture(source, backend)

    if not cap.isOpened():
        selected = "drone camera" if drone_camera else repr(camera_source or 0)
        cap.release()
        sys.exit(f"could not open live camera source {selected}")
    return cap


def capture_live(board, min_corners, camera_source=None, drone_camera=False,
                 width=1920, height=1080, fps=30, sensor_id=0, flip=0,
                 argus_props=DRONE_ARGUS_PROPS, remote_host=None,
                 max_frames=MAX_FRAMES):
    detector = cv2.aruco.CharucoDetector(board)
    cap = open_live_camera(camera_source, drone_camera, width, height, fps,
                           sensor_id, flip, argus_props, remote_host)

    all_charuco_corners = []
    all_charuco_ids = []
    all_focus_scores = []
    image_size = None
    min_views = 3   # run_calibration()'s own floor

    print("--- CONTROLS ---")
    print("Frames are captured automatically whenever the board is detected well enough.")
    if max_frames:
        print(f"The best {max_frames} (by focus score) are kept.")
    else:
        print("Every good frame is kept (no cap).")
    print("Press [ESC] once enough frames are captured, to close the window and run calibration.")
    print("Press [Z] to quit without saving.")
    print("Focus score is the live variance of the grayscale Laplacian; compare it while the board is still.")

    cv2.namedWindow(LIVE_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(LIVE_WINDOW, min(width, 1280), min(height, 720))

    while True:
        try:
            ret, frame = cap.read()
        except Exception:
            # In particular, do not leave an SSH/GStreamer child holding the
            # drone camera if a stream-reader error reaches this loop.
            cap.release()
            cv2.destroyAllWindows()
            raise
        if not ret:
            print("The live camera stream ended before a frame was received.")
            error = np.zeros((min(height, 720), min(width, 1280), 3), dtype=np.uint8)
            cv2.putText(error, "Camera stream ended", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            cv2.putText(error, "Check SSH password, gst-launch, and Argus on the drone.",
                        (30, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(error, "Press Z to close.", (30, 165),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(LIVE_WINDOW, error)
            while True:
                key = cv2.waitKey(100) & 0xFF
                if key in (ord("z"), ord("Z")):
                    break
                if cv2.getWindowProperty(LIVE_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if image_size is None:
            image_size = gray.shape[::-1]  # (width, height)

        # Visual copy to draw detections over
        display_frame = frame.copy()

        # Detect ChArUco corners
        charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

        if marker_corners is not None and len(marker_corners) > 0:
            cv2.aruco.drawDetectedMarkers(
                display_frame,
                marker_corners,
                marker_ids
            )

        marker_count = 0 if marker_ids is None else len(marker_ids)
        charuco_count = 0 if charuco_ids is None else len(charuco_ids)
        focus_score = cv2.Laplacian(gray, cv2.CV_64F).var()

        # Auto-capture: no keypress needed. Once max_frames good views are
        # held, a better-focused one replaces the worst one kept so far,
        # instead of just piling up near-duplicate frames from one long
        # dwell on the board.
        if charuco_corners is not None and len(charuco_corners) >= min_corners:
            if not max_frames or len(all_charuco_corners) < max_frames:
                all_charuco_corners.append(charuco_corners)
                all_charuco_ids.append(charuco_ids)
                all_focus_scores.append(focus_score)
            else:
                worst = min(range(len(all_focus_scores)), key=all_focus_scores.__getitem__)
                if focus_score > all_focus_scores[worst]:
                    all_charuco_corners[worst] = charuco_corners
                    all_charuco_ids[worst] = charuco_ids
                    all_focus_scores[worst] = focus_score

        cv2.putText(
            display_frame,
            f"Focus (Laplacian): {focus_score:.0f}",
            (10, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        frames_label = (f"Captured Frames: {len(all_charuco_corners)}/{max_frames}" if max_frames
                        else f"Captured Frames: {len(all_charuco_corners)}")
        cv2.putText(display_frame, frames_label, (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        cv2.putText(
            display_frame,
            f"ArUco markers: {marker_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            f"ChArUco corners: {charuco_count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        if len(all_charuco_corners) >= min_views:
            status = f"Ready - press ESC to finish and calibrate ({len(all_charuco_corners)} frames)"
            colour = (0, 255, 0)
        else:
            status = f"Need {min_views - len(all_charuco_corners)} more good frame(s) - move the board"
            colour = (0, 0, 255)
        cv2.putText(display_frame, status, (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

        cv2.imshow(LIVE_WINDOW, display_frame)

        key = cv2.waitKey(1) & 0xFF

        # Press ESC to stop auto-capturing and run calibration on the best
        # frames gathered so far.
        if key == 27:
            if len(all_charuco_corners) < min_views:
                print(f"Need at least {min_views} distinct views. Currently have: {len(all_charuco_corners)}")
            else:
                break

        # Press Z to exit without calibrating.
        elif key == ord('z') or key == ord('Z'):
            print("Calibration cancelled.")
            cap.release()
            cv2.destroyAllWindows()
            sys.exit(0)

        if cv2.getWindowProperty(LIVE_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            print("Calibration cancelled (preview window closed).")
            break

    cap.release()
    cv2.destroyAllWindows()
    return all_charuco_corners, all_charuco_ids, image_size


# ---------------------------------------------------------------------------
# 2b. FOLDER OF SAVED IMAGES -- same corner extraction, no live camera needed
# ---------------------------------------------------------------------------
def capture_from_folder(board, images_dir, min_corners):
    detector = cv2.aruco.CharucoDetector(board)
    images = sorted(
        p for p in Path(images_dir).iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
    )
    if not images:
        sys.exit(f"no images (.png/.jpg/.jpeg/.bmp) found in {images_dir}")

    all_charuco_corners = []
    all_charuco_ids = []
    image_size = None

    for p in images:
        frame = cv2.imread(str(p))
        if frame is None:
            print(f"{p.name}: unreadable, skipped")
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]  # (width, height)
        if image_size is None:
            image_size = size
        elif size != image_size:
            print(f"{p.name}: {size} does not match {image_size}, skipped")
            continue

        charuco_corners, charuco_ids, _marker_corners, _marker_ids = detector.detectBoard(gray)
        n = 0 if charuco_corners is None else len(charuco_corners)
        if n < min_corners:
            print(f"{p.name}: {n} corners, skipped (need >= {min_corners})")
            continue

        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)
        print(f"{p.name}: {n} corners, used")

    return all_charuco_corners, all_charuco_ids, image_size


# ---------------------------------------------------------------------------
# 2c. VIDEO FILE (.mkv, .mp4, ...) -- sample frames automatically instead of
#     asking for a keypress, since frames fly by far too fast during decode
#     for a human to hit SPACE on a specific one.
# ---------------------------------------------------------------------------
def capture_from_video(board, video_path, min_corners, frame_step, max_frames, show):
    detector = cv2.aruco.CharucoDetector(board)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"could not open video file {video_path!r}")

    all_charuco_corners = []
    all_charuco_ids = []
    image_size = None
    frame_idx = 0

    print(f"scanning {video_path!r}, checking every {frame_step} frame(s)"
          + (f", stopping at {max_frames} usable frame(s)" if max_frames else ""))
    if show:
        print("preview window open -- press [ESC] to stop scanning early")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_idx % frame_step == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                size = gray.shape[::-1]  # (width, height)
                if image_size is None:
                    image_size = size

                if size == image_size:
                    charuco_corners, charuco_ids, marker_corners, marker_ids = \
                        detector.detectBoard(gray)
                    n = 0 if charuco_corners is None else len(charuco_corners)
                    used = n >= min_corners
                    if used:
                        all_charuco_corners.append(charuco_corners)
                        all_charuco_ids.append(charuco_ids)
                        print(f"frame {frame_idx}: {n} corners, used "
                              f"({len(all_charuco_corners)} total)")
                    else:
                        print(f"frame {frame_idx}: {n} corners, skipped "
                              f"(need >= {min_corners})")

                    if show:
                        display_frame = frame.copy()
                        if marker_corners is not None and len(marker_corners) > 0:
                            cv2.aruco.drawDetectedMarkers(
                                display_frame, marker_corners, marker_ids)
                        cv2.putText(
                            display_frame,
                            f"frame {frame_idx}  corners: {n}  "
                            f"used: {len(all_charuco_corners)}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0) if used else (0, 0, 255), 2)
                        cv2.imshow("ChArUco video scan", display_frame)
                        if (cv2.waitKey(1) & 0xFF) == 27:
                            print("stopped early by user")
                            break

                    if max_frames and len(all_charuco_corners) >= max_frames:
                        break
                else:
                    print(f"frame {frame_idx}: {size} does not match "
                          f"{image_size}, skipped")

            frame_idx += 1
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    return all_charuco_corners, all_charuco_ids, image_size


# ---------------------------------------------------------------------------
# 3. RUN CAMERA CALIBRATION
# ---------------------------------------------------------------------------
def run_calibration(board, all_charuco_corners, all_charuco_ids, image_size):
    # cv2.aruco.calibrateCameraCharuco was removed upstream and no longer
    # exists on this OpenCV build -- board.matchImagePoints() + plain
    # cv2.calibrateCamera() is the modern replacement OpenCV's own docs point
    # to, and works the same for both the live and folder-of-images paths.
    all_obj_points = []
    all_img_points = []
    for corners, ids in zip(all_charuco_corners, all_charuco_ids):
        obj_points, img_points = board.matchImagePoints(corners, ids)
        if obj_points is None or len(obj_points) < 4:
            continue
        all_obj_points.append(obj_points)
        all_img_points.append(img_points)

    if len(all_obj_points) < 3:
        sys.exit(f"only {len(all_obj_points)} usable view(s) after matching "
                  f"board geometry, need >= 3")

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_points, all_img_points, image_size, None, None
    )
    return ret, camera_matrix, dist_coeffs


def main():
    ap = argparse.ArgumentParser(
        description="ChArUco camera calibration, from a live webcam or "
                     "Jetson drone camera, a video file (.mkv, .mp4, ...), "
                     "or a folder of already-saved images.")
    ap.add_argument("--video", default=None,
                     help="calibrate by scanning this video file (e.g. a "
                          ".mkv recording of the board) instead of opening "
                          "the live webcam")
    ap.add_argument("--images-dir", default=None,
                     help="calibrate from this folder of saved images instead "
                          "of opening the live webcam")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--camera-source", default=None, metavar="SOURCE",
                        help="live source: camera index, device path, or "
                             "GStreamer pipeline prefixed with gst: "
                             "(default: camera 0)")
    source.add_argument("--drone-camera", action="store_true",
                        help="open the Jetson drone camera through Argus and "
                             "display its ISP-processed live feed")
    source.add_argument("--remote-host", metavar="SSH_HOST",
                        help="stream the drone camera over SSH from this host "
                             "and display it locally")
    ap.add_argument("--width", type=int, default=1920,
                    help="live drone-camera width (default 1920)")
    ap.add_argument("--height", type=int, default=1080,
                    help="live drone-camera height (default 1080)")
    ap.add_argument("--fps", type=int, default=30,
                    help="live drone-camera frame rate (default 30)")
    ap.add_argument("--sensor-id", type=int, default=0,
                    help="Argus sensor id for --drone-camera (default 0)")
    ap.add_argument("--flip", type=int, default=0,
                    help="Argus/NV video flip method for --drone-camera (default 0)")
    ap.add_argument("--argus-props", default=DRONE_ARGUS_PROPS,
                    help="raw nvarguscamerasrc properties for --drone-camera "
                         f"(default: {DRONE_ARGUS_PROPS})")
    ap.add_argument("--frame-step", type=int, default=FRAME_STEP,
                     help="video mode: only check every Nth decoded frame "
                          f"(default {FRAME_STEP})")
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES,
                     help="video mode: stop after this many usable frames; "
                          "live mode: keep only this many (the sharpest-focus "
                          f"ones seen); 0 = unlimited either way (default {MAX_FRAMES})")
    ap.add_argument("--show", action="store_true",
                     help="video mode: display a preview window while "
                          "scanning (ESC stops scanning early)")
    ap.add_argument("--squares-x", type=int, default=SQUARES_X,
                     help=f"chessboard squares across (default {SQUARES_X})")
    ap.add_argument("--squares-y", type=int, default=SQUARES_Y,
                     help=f"chessboard squares down (default {SQUARES_Y})")
    ap.add_argument("--square-length", dest="square_length_meters", type=float,
                     default=SQUARE_LENGTH_METERS,
                     help="square side, metres -- must match the PRINTED "
                          f"board (default {SQUARE_LENGTH_METERS})")
    ap.add_argument("--marker-length", dest="marker_length_meters", type=float,
                     default=MARKER_LENGTH_METERS,
                     help=f"ArUco marker side, metres (default {MARKER_LENGTH_METERS})")
    ap.add_argument("--dict", dest="aruco_dict", default=ARUCO_DICT,
                     help="ArUco dictionary name, e.g. DICT_5X5_50, DICT_4X4_50 "
                          f"(default {ARUCO_DICT})")
    ap.add_argument("--min-corners", type=int, default=MIN_CORNERS,
                     help=f"minimum ChArUco corners for a frame/image to count "
                          f"(default {MIN_CORNERS})")
    ap.add_argument("--camera-tilt", dest="camera_tilt_deg", type=float,
                     default=None,
                     help="camera mounting tilt, degrees up -- MEASURED "
                          "manually, not solved by this script (default: the "
                          "drone's existing file's value, else "
                          f"{CAMERA_TILT_DEG}, the VQ2 sim-camera spec value, "
                          "a placeholder until the physical mount is measured)")
    ap.add_argument("--camera-offset", dest="camera_offset_body_m", default=None,
                     help="camera lever arm from the CG as x,y,z metres in the body "
                          "frame (fwd, right, down), tape-measured, not solved here "
                          "(default: the drone's existing file's value, else none)")
    drones = sorted(p.name for p in CALIB_ROOT.iterdir() if p.is_dir())
    ap.add_argument("--drone",
                     help="the drone whose camera this is; writes "
                          f"calibration/<drone>/{OUTPUT_NAME}")
    ap.add_argument("-o", "--out", dest="output_json", default=None,
                     help="output JSON path instead of the drone's folder")
    args = ap.parse_args()
    if args.output_json is None:
        if args.drone is None:
            sys.exit(f"name the drone: --drone {{{','.join(drones)}}} (or -o PATH)")
        (CALIB_ROOT / args.drone).mkdir(exist_ok=True)      # a new drone's first calibration
        args.output_json = str(CALIB_ROOT / args.drone / OUTPUT_NAME)

    if args.video and args.images_dir:
        sys.exit("pass only one of --video or --images-dir, not both")
    if (args.drone_camera or args.camera_source or args.remote_host) and (args.video or args.images_dir):
        sys.exit("live camera options are live-only; do not combine them with --video or --images-dir")

    board = build_board(args.squares_x, args.squares_y,
                         args.square_length_meters, args.marker_length_meters,
                         args.aruco_dict)

    if args.video:
        all_charuco_corners, all_charuco_ids, image_size = capture_from_video(
            board, args.video, args.min_corners, args.frame_step,
            args.max_frames, args.show)
    elif args.images_dir:
        all_charuco_corners, all_charuco_ids, image_size = capture_from_folder(
            board, args.images_dir, args.min_corners)
    else:
        all_charuco_corners, all_charuco_ids, image_size = capture_live(
            board, args.min_corners, camera_source=args.camera_source,
            drone_camera=args.drone_camera, width=args.width, height=args.height,
            fps=args.fps, sensor_id=args.sensor_id, flip=args.flip,
            argus_props=args.argus_props, remote_host=args.remote_host,
            max_frames=args.max_frames)

    if len(all_charuco_corners) < 3:
        print(f"Not enough frames captured to calculate data "
              f"(have {len(all_charuco_corners)}, need >= 3).")
        return

    print("\nProcessing calibration matrix...")
    ret, camera_matrix, dist_coeffs = run_calibration(
        board, all_charuco_corners, all_charuco_ids, image_size)

    print(f"Calibration successful! Reprojection Error: {ret:.4f}")

    # -----------------------------------------------------------------------
    # 4. EXPORT INTRINSICS TO JSON -- the mount fields (tilt, lever arm) are
    #    measured elsewhere: keep the existing file's unless given
    # -----------------------------------------------------------------------
    previous = {}
    try:
        with open(args.output_json) as fh:
            previous = json.load(fh)
    except (OSError, ValueError):
        pass
    tilt_deg = args.camera_tilt_deg
    if tilt_deg is None:
        tilt_deg = float(previous.get("camera_tilt_deg", CAMERA_TILT_DEG))
    offset = args.camera_offset_body_m
    if offset is not None:
        offset = [float(v) for v in str(offset).replace(";", ",").split(",")]
        if len(offset) != 3:
            sys.exit("--camera-offset wants x,y,z metres (body fwd, right, down)")
    else:
        offset = previous.get("camera_offset_body_m")
    print(f"Camera tilt: {tilt_deg} deg; lever arm from the CG: {offset} m "
          "(mount measurements carried over / entered, not solved by this script)")

    calibration_data = {
        "reprojection_error": ret,
        "camera_matrix": camera_matrix.tolist(),
        "distortion_coefficients": dist_coeffs.tolist(),
        "image_width": image_size[0],
        "image_height": image_size[1],
        "camera_tilt_deg": tilt_deg,
        "board": {
            "squares_x": args.squares_x,
            "squares_y": args.squares_y,
            "square_length_meters": args.square_length_meters,
            "marker_length_meters": args.marker_length_meters,
            "aruco_dict": args.aruco_dict,
        },
    }
    if offset is not None:
        calibration_data["camera_offset_body_m"] = offset

    with open(args.output_json, "w") as json_file:
        json.dump(calibration_data, json_file, indent=4)

    print(f"Intrinsic matrices exported successfully to '{args.output_json}'")


if __name__ == "__main__":
    main()
