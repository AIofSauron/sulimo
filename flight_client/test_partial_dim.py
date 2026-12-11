"""DET_V3_PARTIAL_DIM: the partial fit's second chance on a dim ring.

A synthetic near ring at the 960 tap: red everywhere but a 450 x 390 px opening open to the bottom border (the
members at x 250 / 700, the top bar at y 150). At R 38, G = B 4 (dominance 34, dom/R 0.89: the ring under gate 9
on 0185~inA) below row 250, R 60 above it, the flown mask holds only the upper ring, no opening region is
bounded and the flown partial gives nothing; the arm fits it. At
R 200 the flown partial fits it and the arm must change nothing. Each case runs in its own process (the
parameters bind at import), through the Python reference and the C++ frame path (`--native both`, frame-native,
what the board flies), and the two must agree to the last digit.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

CHILD = r"""
import sys, os, json
ROOT, native, arm, red, grow, maxoff = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]),
                                     float(sys.argv[6]))
sys.path[:0] = [ROOT + "/tools/replay", ROOT + "/flight_client", ROOT + "/onboard"]
os.chdir(ROOT)
import params
params.override({"DET_V3_PARTIAL_DIM": bool(arm), "DET_V3_PARTIAL_DIM_GROW": grow, "DET_V3_PARTIAL_DIM_MAX_OFF_DEG": maxoff,
                 "DET_CALIB_FRAME_W": 960.0}, "test_partial_dim")
import numpy as np
import v1pv2_frames as V
img = np.zeros((540, 960, 3), np.uint8)
img[...] = (4, 4, red)
if red < 45:                 # the upper part bright enough for the flown mask, the lower part dim
    img[:250] = (4, 4, 60)
img[150:, 250:700] = (60, 60, 60)
if native:
    gd, det, a = V.build_detector("gollum")
    pub, _first, _ = V.frame_rows(gd, det, img)
else:
    from seqlib.args import parse_args
    a = parse_args(["--drone", "gollum", "--profile", "course_0185", "--camera", "off", "--native", "off",
                    "--native-cuda", "allow", "--gate-detector", "V1pV2"])
    params.override(V.BUDGETS_OFF, "test_partial_dim")
    import gate_hold
    from seqlib.geometry import gate_range_window
    r0, r1 = gate_range_window(a)
    gd, det = gate_hold.GateMeasurement(a.gate_range_m, min_area_px=a.gate_min_area_px, range_min_m=r0,
                                        range_max_m=r1)._detector()
    pub = det.observe_all([d for d in det.detect(img) if d.label == gd.GATE_LABEL], img_bgr=img)
rows = [[o.nf_feature, [int(x) for x in o.bbox_used], repr(float(o.range_m)),
         [repr(float(x)) for x in o.normal_body_xyz], repr(float(o.range_sigma_m)), repr(float(o.area_px))]
        for o in pub if o.method.endswith("+partial")]
print("ROWS" + json.dumps(rows))
"""


def run(native, arm, red, grow=0.10, maxoff=30.0):
    p = subprocess.run([sys.executable, "-c", CHILD, ROOT, str(native), str(arm), str(red), str(grow), str(maxoff)], capture_output=True,
                       text=True, timeout=900)
    line = [x for x in p.stdout.splitlines() if x.startswith("ROWS")]
    assert p.returncode == 0 and line, p.stderr[-3000:]
    return json.loads(line[0][4:])


def test_dim_ring_flown_nothing_arm_fits_python_equals_cpp():
    off_py = run(0, 0, 38)
    assert off_py == [], f"the flown partial fitted the dim ring: {off_py}"
    on_py, on_cpp = run(0, 1, 38), run(1, 1, 38)
    assert len(on_py) == 1 and on_py[0][0] == "partial-dim-LRT", on_py
    r = float(on_py[0][2])
    # 450 px between the members at the 960 tap (fx ~ half the 1920 calibration's) for a 1.394 m opening:
    # a fit 2-3 m out, not a degenerate one
    assert 1.5 < r < 4.0, on_py
    assert on_cpp == on_py, f"C++ {on_cpp} != Python {on_py}"


def test_bright_ring_arm_changes_nothing():
    off_py, on_py, on_cpp = run(0, 0, 200), run(0, 1, 200), run(1, 1, 200)
    assert len(off_py) == 1 and off_py[0][0] == "partial-LRT", off_py
    assert on_py == off_py and on_cpp == off_py, (off_py, on_py, on_cpp)


def test_growth_guard():
    """The widened ring here is between 1.5x and 3x the flown upper part: a guard at 3x refuses it in both, 1.5x passes."""
    assert run(0, 1, 38, grow=2.0) == [] and run(1, 1, 38, grow=2.0) == []
    assert len(run(1, 1, 38, grow=0.5)) == 1


def test_axis_guard():
    """The synthetic fit's normal is a few degrees off the camera axis: a 0.5 deg bound refuses it in both halves."""
    assert run(0, 1, 38, maxoff=0.5) == [] and run(1, 1, 38, maxoff=0.5) == []
