"""Which camera calibration a recorded run flew: stdlib only, so every tool (the replay, the torch tools under tools/eval,
tools/sim_racing, tools/video) resolves a log's camera the same way without importing the replay.

    calibration_for(drone, run_no)   the archived file a run flew, or None for the drone's live file (v1pv2_frames' rule)
    log_calibration(drone, run_no)   the file itself: calibration_for, else calibration/<drone>/camera_intrinsics.json
                                     (camera_model's lookup: either spelling calibrate_camera.py has written), or None
                                     when the drone has no calibration file
    run_number(run_dir)              '0185_auto' -> 185, None when the name does not start with a number

camera_model.py (AIGP_DRONE / ~/.drone_name) reads the same calibration/<drone>/ file on the board, so a replay or a tool given
the run's drone and number solves with what the drone flew.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
CALIB_ROOT = os.path.join(REPO, "calibration")
_CALIB_NAMES = ("camera_intrinsics.json", "calibration_intrinsics.json")   # flight_client/camera_model._CALIB_NAMES

# Gollum's camera was recalibrated 2026-09-21 in a session numbered 0170-0178: runs up to 0169
# flew the archived file (fx 1280.079), runs from 0179 the live one (fx 1267.531). Keyed by run
# number, never by file date (no RTC on the boards). Frodo's and Bilbo's K did not change.
ARCHIVE_CALIB = {"gollum": (169, "calibration/gollum/archive/2026-09-21_before_recal/camera_intrinsics.json")}


def run_number(run_dir):
    base = os.path.basename(os.path.normpath(run_dir))
    head = base.split("_")[0]
    return int(head) if head.isdigit() else None


def calibration_for(drone, run_no):
    """The calibration file run `run_no` of `drone` flew, or None for the drone's live file."""
    a = ARCHIVE_CALIB.get(drone)
    if a is not None and run_no is not None and run_no <= a[0]:
        return os.path.join(REPO, a[1])
    return None


def live_calibration(drone):
    """calibration/<drone>/camera_intrinsics.json (or the other spelling), None when the drone has neither."""
    for name in _CALIB_NAMES:
        path = os.path.join(CALIB_ROOT, str(drone).lower(), name)
        if os.path.exists(path):
            return path
    return None


def log_calibration(drone, run_no=None):
    """The calibration file run `run_no` of `drone` flew (archived by run number, else live); None: no such drone file."""
    if not drone:
        return None
    return calibration_for(str(drone).lower(), run_no) or live_calibration(drone)
