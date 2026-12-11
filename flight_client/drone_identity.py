"""Which drone this process is, and which calibration file that means -- one place, no default.

Two sources, and nothing else:

  1. the AIGP_DRONE parameter (flight_client/params.yaml; `--drone` sets it, a run yaml's `params:` or `--param AIGP_DRONE=x`
     may too): the explicit choice, which wins;
  2. the machine's identity: ~/.drone_name, written on each board by `sync-drone.sh DRONE name`.

With neither (or both empty) there is NO drone: resolve() raises DroneNotNamed naming both, and a caller that needs a drone
stops. There is no default drone and no other drone's calibration is ever used for it (it was Bilbo's, with a warning, until
2026-11-17). An offline tool without a drone passes one (--drone, or params.override({"AIGP_DRONE": ...}, why)) or runs the
sim pinhole explicitly (DET_CALIB false).

stdlib + params only.
"""
import hashlib
import os

import params

DRONE_FILE = "~/.drone_name"
CALIB_NAMES = ("camera_intrinsics.json", "calibration_intrinsics.json")   # calibrate_camera.py has written each of them
CALIB_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration")


class DroneNotNamed(RuntimeError):
    """No AIGP_DRONE parameter and no ~/.drone_name."""


class CalibrationMissing(RuntimeError):
    """The drone's calibration file is not there (or not usable)."""


def _clean(x):
    return str(x or "").strip().lower()


def file_name(path=DRONE_FILE):
    """the drone ~/.drone_name names (lower case), or None when the file is absent or empty"""
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as fh:
            return _clean(fh.read()) or None
    except OSError:
        return None


def lookup(explicit=None, path=DRONE_FILE):
    """(name, source) or (None, None): `explicit` (a --drone given), else the AIGP_DRONE parameter, else ~/.drone_name"""
    if _clean(explicit):
        return _clean(explicit), "--drone"
    name = _clean(params.get("AIGP_DRONE", live=True))
    if name:
        return name, "param AIGP_DRONE (%s)" % (params.provenance().get("AIGP_DRONE") or params.FILE_SOURCE)
    name = file_name(path)
    if name:
        return name, "file %s" % path
    return None, None


def resolve(explicit=None, who="", path=DRONE_FILE):
    """(name, source); raises DroneNotNamed naming both sources when there is none"""
    name, source = lookup(explicit, path)
    if name is None:
        raise DroneNotNamed(
            "%sno drone is named: neither the AIGP_DRONE parameter (--drone NAME, or `--param AIGP_DRONE=NAME`, or a run yaml's "
            "`params:`) nor the file %s (the board's machine name: `sync-drone.sh DRONE name`) says which drone this is, and no "
            "drone's calibration is guessed. Name one (an offline tool: its --drone, or DET_CALIB false for the sim pinhole)."
            % (who + ": " if who else "", path))
    return name, source


def calibration_path(drone, root=CALIB_ROOT):
    """calibration/<drone>/camera_intrinsics.json (or the older spelling); raises CalibrationMissing when neither is there"""
    if not drone:
        raise CalibrationMissing("calibration_path: no drone given")
    tried = [os.path.join(root, drone, n) for n in CALIB_NAMES]
    for p in tried:
        if os.path.isfile(p):
            return p
    raise CalibrationMissing("no calibration file for drone %r: looked for %s (calibration/README.md: calibrate this drone's camera; or pass an existing "
                             "file, `--param DET_CALIB_JSON=FILE`, or the sim pinhole explicitly, `--param DET_CALIB=false`; or name the drone "
                             "that has one)" % (drone, " and ".join(tried)))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()
