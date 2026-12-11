"""The blind-start refusal (seqlib.args, seqlib.geometry.blind_start; 2026-10-14, the rule per detector 2026-11-21).

    python3 -m pytest -q onboard/test_blind_start.py

WHAT COUNTS AS SEEN (geometry.blind_rule). A run whose fixes come from the simulator's corner camera or the map fake
(--gate-source fake), or from the classical fits, needs a WHOLE opening (four inner corners) in the picture: the corner
camera reports nothing less. A camera run whose detector runs v2's corner path (V1pV2, V3) needs what that path can range-fit
(geometry.v2_fittable): four or more of the gate's eight corners in the picture, 3 px in at the tap width, not three on a
line, and, under DET_V2_RING_SPAN, three of one ring. The 2+2 top strip of a gate whose bottom half is under the picture
counts: V3 ranged gate 1 from it (v2+pnp+trusted+mixed, 7.3 m) through Gazebo's whole 25 deg climb and hover at 1.39 m,
worst gap 0.034 s, three runs (~/aigp_results_sitl25/tilt25_v3, 2026-11-20).

THE GSC RULE (geometry.gsc_findable; ml_gsc, the drone's default, and v3_gsc: any camera run whose fusion takes GSC's partial
rows, --gate-map-partial). The start needs only a detection the fusion accepts (any accepted row resets the lost timer;
Neel 2026-11-21, "It should just be a detection for it to start"), and GSC finds a gate from one side of its ring: both outer
corners of that side 4 deg (GSC_EDGE_MARGIN_DEG) inside the picture. Measured 2026-11-21, ml_gsc in Gazebo, 25 deg camera,
gate 1 at 7.3 m, the hover stepped 1.39 -> 2.8 m: gate-1 rows accepted on every frame GSC took with the 2+2 strip in view
(worst gap 0.08 s), and from the top bar alone while its outer corners were 3.5 deg or more inside; none under 2 deg. The
main net alone (learned without GSC) ranged gate 1 only from the whole opening: its strip fits go out unranged under
DET_V2_RING_SPAN and the fusion leaves them ambiguous, so it keeps the whole-opening rule. runs/course.yaml, climb 0.2 m/s,
hover 4 s, lens 0.085 m on the pad, --gate-lost-s 3, `--gate-detector learned --gate-map-preset gpn`:

    mount     --hover-alt  what GSC finds                                          blind     --gate-lost-s 3
    +25 deg   1.39 m       gate 1's top bar the whole way (4 deg in to 2.04 m)      0.0 s     parses
    +25 deg   2.30 m       nothing above 2.04 m of climb                            5.3 s     refused, naming 2.04 m
    +30 deg   1.39 m       the top bar to 1.40 m of climb                           0.0 s     parses
    +25 deg   1.39 m       learned WITHOUT GSC: the whole opening only              8.8 s     refused, naming 0.44 m

THE WHOLE-OPENING RULE (the racing line's sim profile, runs/gazebo_racing_line_50deg.yaml, --gate-source fake). From the
start box (nose north, level) a 25 deg up camera sees gate 1's whole inner opening only while the climb is under 0.44 m
(Gollum's lens: the picture's bottom edge is 23.8 deg below the axis, so 1.2 deg above the horizon; the corner camera in the
simulator agrees: whole at 0.45 m, gone by 0.57 m). The expected numbers:

    mount     --hover-alt  climb 0.3 m/s, hover 4 s   blind      --gate-lost-s 3
    +25 deg   1.35 m       (1.35 - 0.44) / 0.3 + 4    8.6 s      refused, naming 0.44 m
    +25 deg   0.40 m       never above 0.44           0.0 s      parses
    -2.2 deg  1.35 m       (Gollum's file, 0185)      0.0 s      parses: every mount flown sees gate 1
    +25 deg   1.35 m       --gate-lost-s 30           8.6 s      parses (the guard is the lost timer's)

with the lens at Gollum's taped 0.085 m on the pad; the sim profile's -0.013 m lens (its CG on the
floor) moves the look height up by the 0.098 m difference, to 0.54 m.

THE V2 RULE (runs/course.yaml, V3, the camera through --fake-camera-real, climb 0.2 m/s, hover 4 s, lens 0.085 m on the pad,
--gate-lost-s 3). Gate 1 is 7.4 m out, its centre 1.39 m up: inner top corners 2.14 m, outer 2.74 m.

    mount     --hover-alt  what is fittable                                        blind     --gate-lost-s 3
    +25 deg   1.39 m       the top strip the whole way (its inner corners leave     0.0 s     parses
                           the picture past 1.91 m of climb)
    +25 deg   1.39 m       DET_V2_RING_SPAN on: the strip is a bearing; the whole   8.8 s     refused, naming 0.42 m
                           opening only (the old rule's 8.8 s)
    +30 deg   1.39 m       the strip until 1.28 m of climb (the bottom edge +6.2)   4.5 s     refused, naming 1.28 m
    +40 deg   1.39 m       nothing, from the pad up (the bottom edge +16.2 deg,     11.0 s    refused, "from the pad:
                           over the inner top corners' +15.2)                                 nothing"
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")):
    if p not in sys.path:
        sys.path.insert(0, p)

RACING = ["--fake", "--drone", "gollum", "--profile", "gazebo_racing_line_50deg"]
TAPED = ["--pad-camera-height", "0.085"]   # Gollum's taped lens height (the profile carries the sim's -0.013)


def _run(args):
    """Each parse in its own interpreter: the profile's DET_CAMERA_TILT_DEG binds camera_model at import."""
    import subprocess
    code = ("import sys; sys.path[:0] = %r\n"
            "from seqlib.args import parse_args\nfrom seqlib.geometry import blind_start\n"
            "a = parse_args(%r)\nb, look, what = blind_start(a)\nprint('BLIND %%.2f LOOK %%.2f' %% (b, look))\n"
            % ([os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")], list(args)))
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=300)


def test_racing_mount_at_gate_height_is_refused():
    p = _run(RACING + TAPED + ["--hover-alt", "1.35", "--gate-lost-s", "3"])
    assert p.returncode == 2, p.stdout + p.stderr
    assert "the start is blind for 8.6 s, past --gate-lost-s 3" in p.stderr, p.stderr[-600:]
    assert "above 0.44 m of climb" in p.stderr and "at --hover-alt 1.35 m: nothing" in p.stderr, p.stderr[-600:]


def test_racing_mount_at_the_look_height_parses():
    p = _run(RACING + TAPED + ["--hover-alt", "0.40", "--gate-lost-s", "3"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 0.40" in p.stdout, p.stdout + p.stderr[-600:]


def test_the_sim_profile_as_it_stands():
    # its lens 0.013 m under the floor-level CG, 0.098 m lower than the taped one: the look height is
    # 0.44 + 0.098 = 0.54 m, and the profile's 0.40 m hover is never blind
    p = _run(RACING)
    assert p.returncode == 0 and "BLIND 0.00 LOOK 0.40" in p.stdout, p.stdout + p.stderr[-600:]
    p = _run(RACING + ["--hover-alt", "1.35", "--gate-lost-s", "30"])
    assert p.returncode == 0 and "BLIND 8.05 LOOK 0.54" in p.stdout, p.stdout + p.stderr[-600:]


def test_racing_mount_with_the_old_30_s_guard_parses():
    p = _run(RACING + TAPED + ["--hover-alt", "1.35", "--gate-lost-s", "30"])
    assert p.returncode == 0 and "BLIND 8.55 LOOK 0.44" in p.stdout, p.stdout + p.stderr[-600:]


def test_the_flown_mount_is_never_blind():
    p = _run(["--fake", "--drone", "gollum", "--profile", "course_0185", "--gate-source", "fake", "--camera", "off"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 1.35" in p.stdout, p.stdout + p.stderr[-600:]


# --- the v2 rule (geometry.blind_rule / v2_fittable), on runs/course.yaml with V3 (its detector until 2026-12-10) ---------------
COURSE = ["--fake", "--drone", "gollum", "--profile", "course", "--fake-camera-real", "--gate-detector", "V3", "--gate-map-preset", "none"]


def _tilt_config(tmp_path, tilt_deg, **extra):
    """A run config (layer 3) mounting the camera `tilt_deg` up, as sim/scenarios/course_gazebo_tilt25.yaml does."""
    f = tmp_path / ("tilt%g.yaml" % tilt_deg)
    f.write_text("params:\n  DET_CALIB: 1\n  DET_CAMERA_TILT_DEG: %g\n" % tilt_deg
                 + "".join("  %s: %s\n" % kv for kv in extra.items()))
    # the check judges the run file's planned tilt (camera_tilt_planned_deg), so the plan and its table move with the mount
    return ["--run-config", str(f), "--camera-tilt-planned-deg", "%g" % tilt_deg,
            "--course-se3-table", "courses/pq1/traj_loop21_yaw_tilt%02d.csv" % tilt_deg]


def test_v2_fittable_views():
    from seqlib.geometry import v2_fittable
    i, o = [True] * 4, [True] * 4
    top = [True, True, False, False]                      # TL TR of a ring (inner 0-3, outer 4-7: TL TR BR BL)
    assert v2_fittable(i + [False] * 4)                   # the whole opening
    assert v2_fittable([False] * 4 + o)                   # the whole ring
    assert v2_fittable(top + top)                         # the 2+2 top strip: the 25 deg hover's view
    assert not v2_fittable([False] * 4 + top)             # two outer corners: a bearing
    assert not v2_fittable(top + [True, False, False, False])        # three corners: no trusted pose
    assert not v2_fittable(top + top, min_corners=5)                 # the localize filter's confirmed count
    assert not v2_fittable(top + top, ring_span=True)                # DET_V2_RING_SPAN: the strip spans no ring
    assert v2_fittable([True, True, True, False] + [False, True, False, False], ring_span=True)   # 3 inner + outer TR
    assert not v2_fittable([True, True, True, False] + [True, False, False, False])   # ... + outer TL: TL-TL-BR on the diagonal
    # the diagonal: outer TL, inner TL, inner BR on one line through the centre, plus one more -> degenerate
    assert not v2_fittable([True, False, True, False] + [True, True, False, False])
    assert v2_fittable([True, True, False, False] + [True, False, False, True])   # left strip + one: general position


def test_course_at_25_deg_hovering_at_1_39_parses(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 25) + ["--gate-lost-s", "3"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 1.39" in p.stdout, p.stdout + p.stderr[-600:]


def test_course_at_25_deg_with_ring_span_is_the_whole_opening_again(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 25, DET_V2_RING_SPAN="true") + ["--gate-lost-s", "3"])
    assert p.returncode == 2, p.stdout + p.stderr
    assert "the start is blind for 8.8 s, past --gate-lost-s 3" in p.stderr, p.stderr[-600:]
    assert "above 0.42 m of climb" in p.stderr and "at --hover-alt 1.39 m: nothing" in p.stderr, p.stderr[-600:]


def test_course_at_30_deg_is_refused_at_the_hover(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 30) + ["--gate-lost-s", "3"])
    assert p.returncode == 2, p.stdout + p.stderr
    assert "the start is blind for" in p.stderr and "past --gate-lost-s 3" in p.stderr, p.stderr[-600:]
    assert "above 1.28 m of climb" in p.stderr and "at --hover-alt 1.39 m: nothing" in p.stderr, p.stderr[-600:]


def test_course_at_40_deg_is_blind_from_the_pad(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 40) + ["--gate-lost-s", "30"])
    assert p.returncode == 0 and "BLIND 11.00 LOOK 0.00" in p.stdout, p.stdout + p.stderr[-600:]
    p = _run(COURSE + _tilt_config(tmp_path, 40) + ["--gate-lost-s", "3"])
    assert p.returncode == 2 and "from the pad: nothing" in p.stderr, p.stdout + p.stderr[-600:]


# --- the GSC rule (geometry.gsc_findable): ml_gsc, the drone's default, and v3_gsc ------------------------------------------------------
ML_GSC = ["--gate-detector", "learned", "--gate-map-preset", "gpn", "--no-gate-map-view-corr"]
V3_GSC = ["--gate-detector", "V3", "--gate-map-preset", "gpn", "--no-gate-map-view-corr"]      # selectable (the drone's default is ml_gsc)


def test_gsc_findable_views():
    from seqlib.geometry import gsc_findable
    top = [True, True, False, False]
    assert gsc_findable([False] * 4 + top)                         # the top bar alone (outer TL TR): the measured view
    assert gsc_findable(top + top)                                 # the 2+2 top strip
    assert gsc_findable([False] * 4 + [False, True, True, False])  # the right bar (outer TR BR)
    assert gsc_findable([False] * 4 + [True, False, False, True])  # the left bar (outer BL TL)
    assert not gsc_findable(top + [True, False, False, False])     # one outer corner: no whole side of the ring
    assert not gsc_findable(top + [True, False, True, False])      # opposite corners: no side
    assert not gsc_findable([True] * 4 + [False] * 4)              # inner corners only: no outer side in the picture


def test_the_drone_default_run_config_runs_the_gsc_rule():
    import subprocess
    code = ("import sys; sys.path[:0] = %r\n"
            "from seqlib.args import parse_args\nfrom seqlib.geometry import blind_rule\n"
            "a = parse_args(%r)\nprint('RULE', blind_rule(a)[0])\n"
            % ([os.path.join(HERE, "msp"), HERE, os.path.join(REPO, "flight_client")],
               COURSE[:COURSE.index("--gate-detector")] + ["--run-config", "runs/detector/ml_main_net.yaml", "--no-gate-map-view-corr"]))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=300)
    assert p.returncode == 0 and "RULE gsc" in p.stdout, p.stdout + p.stderr[-600:]


def test_ml_gsc_at_25_deg_hovering_at_1_39_parses(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 25) + ML_GSC + ["--gate-lost-s", "3"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 1.39" in p.stdout, p.stdout + p.stderr[-600:]


def test_v3_gsc_at_25_deg_hovering_at_1_39_parses(tmp_path):
    """v3_gsc (selectable; the drone's default is ml_gsc) at the planned 25 deg: the GSC rule, the start needs a detection"""
    p = _run(COURSE + _tilt_config(tmp_path, 25) + V3_GSC + ["--gate-lost-s", "3"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 1.39" in p.stdout, p.stdout + p.stderr[-600:]


def test_ml_gsc_at_30_deg_hovering_at_1_39_parses(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 30) + ML_GSC + ["--gate-lost-s", "3"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 1.39" in p.stdout, p.stdout + p.stderr[-600:]


def test_ml_gsc_above_the_top_bar_is_refused(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 25) + ML_GSC + ["--hover-alt", "2.3", "--gate-lost-s", "3"])
    assert p.returncode == 2, p.stdout + p.stderr
    assert "the start is blind for 5.3 s, past --gate-lost-s 3" in p.stderr, p.stderr[-600:]
    assert "above 2.04 m of climb" in p.stderr and "at --hover-alt 2.3 m: nothing" in p.stderr, p.stderr[-600:]


def test_learned_without_gsc_is_the_whole_opening(tmp_path):
    p = _run(COURSE + _tilt_config(tmp_path, 25) + ["--gate-detector", "learned", "--gate-lost-s", "3"])
    assert p.returncode == 2, p.stdout + p.stderr
    assert "the start is blind for 8.8 s, past --gate-lost-s 3" in p.stderr, p.stderr[-600:]
    assert "above 0.44 m of climb" in p.stderr and "the whole opening" in p.stderr, p.stderr[-600:]


# --- the tilt judged is the run file's camera_tilt_planned_deg, not the calibration's -----------------------------------------
def test_the_planned_tilt_is_judged_not_the_calibration():
    # Gollum's calibration file says -2.2 deg (the whole opening in view from any height); runs/course.yaml plans 25: judged at 25
    p = _run(COURSE + ["--gate-detector", "learned", "--gate-lost-s", "3"])
    assert p.returncode == 2, p.stdout + p.stderr
    assert "the start is blind for 8.8 s" in p.stderr and "+25.0 deg up, camera_tilt_planned_deg" in p.stderr, p.stderr[-600:]
    # the GSC modes (the drone's default ml_gsc, and v3_gsc) at the same plan start
    p = _run(COURSE + ML_GSC + ["--gate-lost-s", "3"])
    assert p.returncode == 0 and "BLIND 0.00 LOOK 1.39" in p.stdout, p.stdout + p.stderr[-600:]
