"""pytest defaults for flight_client.

The v2 gate tests (test_gate_segment_v2, test_gate_verdict_v2,
test_gate_detector_v2_path) read gate_detector / camera_model module globals,
which resolve to the SIM pinhole (fx 320 @ 640x360) unless a drone and
DET_CALIB=1 are set before the first import. The drone is gollum: this
repository carries calibration/gollum/camera_intrinsics.json and no other
(docs/history/provenance.md), and a drone without a file gets the sim pinhole, in which
the rendered gates are never found. Whichever test module pytest
collects first performs that import, so the defaults must be set here, before
collection, not inside a test file. setdefault: an explicit environment wins.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import params                                         # noqa: E402

if params.get("AIGP_DRONE", live=True) is None:       # was os.environ.setdefault: AIGP_DRONE is a parameter now
    params.override({"AIGP_DRONE": "gollum"}, "test: conftest")   # the one calibration here (calibration/gollum/)
