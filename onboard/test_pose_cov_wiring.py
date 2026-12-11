#!/usr/bin/env python3
"""--gate-map-pose-cov reaches the fusion, the worker and PREFLIGHT, and is OFF (the fixed model, untouched) by default.

    python3 onboard/test_pose_cov_wiring.py

The option itself is tested where it acts (flight_client/test_map_fusion.py, test_map_fusion_native.py, test_pose_uncertainty.py);
this checks the glue: the arguments, the Noise they build, the noise file's path and contents, the worker's parameter row, and the
PREFLIGHT refusals (no --gate-map, a noise file that does not load).
"""
import io
import os
import sys
import contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)

FAILS = []


def chk(cond, what, detail=""):
    print(("PASS " if cond else "FAIL ") + what + (("  " + detail) if detail else ""))
    if not cond:
        FAILS.append(what)


import map_fusion                                # noqa: E402
import pose_uncertainty                          # noqa: E402
import seqlib.args as sa                         # noqa: E402
from seqlib.map_noise import map_noise, pose_cov_noise_path   # noqa: E402

BASE = ["--fake", "--drone", "gollum", "--gate-source", "fake", "--gate-map", "--gate-map-tau-c", "0"]


def parse(extra):
    return sa.parse_args(BASE + extra)


a_off = parse([])
n_off, n_def = map_noise(a_off), map_fusion.Noise()
chk(a_off.gate_map_pose_cov is False and vars(n_off) == vars(n_def),
    "off by default: the Noise built is map_fusion.Noise() to the last attribute", f"pose_cov {a_off.gate_map_pose_cov}")

a_on = parse(["--gate-map-pose-cov", "--gate-map-cov-scale", "2", "--gate-map-cov-floor-m", "0.07", "--gate-map-cov-map-sigma", "0.2",
              "--gate-map-cov-normal-floor-deg", "1.5"])
n_on = map_noise(a_on)
chk(n_on.pose_cov is True and (n_on.cov_scale, n_on.cov_floor_m, n_on.cov_map_sigma) == (2.0, 0.07, 0.2)
    and abs(n_on.cov_normal_floor_deg - 1.5) < 1e-12, "on: the command line's four numbers reach map_fusion.Noise",
    f"{n_on.cov_scale} {n_on.cov_floor_m} {n_on.cov_map_sigma} {n_on.cov_normal_floor_deg}")
chk({k: v for k, v in vars(n_on).items() if not k.startswith("cov_") and k != "pose_cov"} ==
    {k: v for k, v in vars(n_def).items() if not k.startswith("cov_") and k != "pose_cov"},
    "on: every fixed-model number of the Noise is untouched")

p = pose_cov_noise_path(a_on)
kinds = pose_uncertainty.load_noise_file(p)
chk(os.path.isabs(p) and os.path.exists(p) and {"classical", "v2", "net", "partial"} <= set(kinds),
    "the shipped noise file is found from the repository and loads (classical, v2, net, partial)", f"{p}: {sorted(kinds)}")

for extra, what in ((["--gate-map-pose-cov", "--gate-map-cov-noise", "/nonexistent/noise.json"], "a noise file that does not exist"),
                    (["--gate-map-pose-cov", "--gate-map-cov-scale", "0"], "a zero covariance scale")):
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            parse(extra)
        chk(False, "PREFLIGHT refuses " + what)
    except SystemExit:
        chk("gate-map" in err.getvalue(), "PREFLIGHT refuses " + what, err.getvalue().strip().splitlines()[-1][:110])

import params                                    # noqa: E402
chk(params.get("POSE_COV_NOISE_FILE", live=True) == "", "the worker's POSE_COV_NOISE_FILE is empty by default (no annotator is built)")

# what the worker builds the annotator from (vision_proc.pose_unc): the detector's own constants, the ones the calibration used
import gate_detector as gd                      # noqa: E402
geo, cam = pose_uncertainty.GateGeometry.from_detector(), pose_uncertainty.CameraGeometry.from_detector()
chk(abs(geo.outer_half_m - 2.69875 / 2.0) < 1e-9 and abs(geo.inner_half_m - 1.4986 / 2.0) < 1e-9,
    "the worker's gate geometry is the PQ1 frame (2.69875 m outer, 1.4986 m opening)", f"{geo.outer_half_m:.6f} / {geo.inner_half_m:.6f} half sizes")
chk(cam.K[0, 0] == gd.CAMERA_MATRIX[0][0] and cam.frame_scale == gd.FRAME_SCALE and abs(cam.tilt_rad - gd.CAMERA_TILT) < 1e-12,
    "the worker's camera geometry is gate_detector's K, tap scale and mount tilt", f"fx {cam.K[0, 0]:.1f}, scale {cam.frame_scale}")
chk(set(pose_uncertainty.load_noise_file(p).keys()) >= {"classical", "v2"} and
    pose_uncertainty.PoseUncertainty(cam, geo, pose_uncertainty.load_noise_file(p)).partial is not None,
    "the annotator builds from the shipped file with its partial model")

print("\n%d failure(s)" % len(FAILS))
sys.exit(1 if FAILS else 0)
