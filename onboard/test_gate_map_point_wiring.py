#!/usr/bin/env python3
"""GPN's fusion options reach the fusion, and every one is OFF by default (main's flown fusion, bit for bit).

    python3 onboard/test_gate_map_point_wiring.py

The options act in flight_client/map_fusion.py and its C++ twin (test_map_fusion_integrate.py, test_map_fusion_native.py); this
checks the glue (onboard/seqlib/args.py, seqlib/map_noise.py, StartSequence.start_map): the defaults, the --gate-map-preset gpn
values, what the arguments parse to, the Noise and keyword arguments they build, the map each file name loads, the fusion
start_map builds for both --native-est settings, and the PREFLIGHT refusals.
"""
import contextlib
import io
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for _p in ("onboard/msp", "onboard", "flight_client"):
    _q = os.path.join(REPO, _p)
    if _q not in sys.path:
        sys.path.insert(0, _q)

FAILS = []


def chk(cond, what, detail=""):
    print(("PASS " if cond else "FAIL ") + what + (("  " + str(detail)) if detail else ""))
    if not cond:
        FAILS.append(what)


import map_fusion                                          # noqa: E402
import seqlib.args as sa                                   # noqa: E402
from seqlib.map_noise import map_gates, map_kwargs, map_noise   # noqa: E402

BASE = ["--fake", "--drone", "gollum", "--gate-source", "fake", "--gate-map", "--gate-map-tau-c", "0"]


def parse(extra):
    return sa.parse_args(BASE + extra)


def refused(extra, what):
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            parse(extra + ["--native-est", "on"])
        chk(False, "PREFLIGHT refuses " + what)
    except SystemExit:
        chk("gate-map" in err.getvalue(), "PREFLIGHT refuses " + what, err.getvalue().strip().splitlines()[-1][:110])


MEAS = tuple(map_fusion.MAP_SIGMA_HV_MEASURED)

# ---- 1. the defaults: every switch off, the fusion as flown --------------------------------------------------------------
a = parse([])
chk(a.gate_map_preset == "none" and a.gate_map_point == "as_is" and a.gate_map_file == "survey" and not a.gate_map_partial
    and not a.gate_map_capture_epochs and a.gate_map_near_field_m == 0.0 and not a.gate_map_states and not a.gate_map_row_cov
    and a.gate_map_floors == "off", "defaults: no preset, point as_is, the survey map, no partial rows, one rewind per call, "
    "no near field, no map states, no row covariance, the fixed floors")
chk(vars(map_noise(a)) == vars(map_fusion.Noise()), "default: the Noise is map_fusion.Noise() to the last attribute")
LX = dict(lost_exit_frames=3, lost_exit_margin=13.8)       # the lost exit, on by default since 2026-11-22 (map_fusion._lost_exit)
chk(map_kwargs(a) == LX, "default: start_map passes the lost exit's two keyword arguments and nothing else", map_kwargs(a))
chk(map_kwargs(parse(["--gate-map-lost-exit-frames", "0"])) == {},
    "--gate-map-lost-exit-frames 0: start_map passes no extra keyword argument (the latch, as flown)")
sv = map_fusion.load_map()
chk(all((g["p"] == r["p"]).all() and (g["axis"] == r["axis"]).all() for g, r in zip(map_gates(a), sv)),
    "default: the fusion's map is map_fusion.load_map() (the survey)")

# ---- 2. --gate-map-preset gpn: GPN's fusion as scored ------------------------------------------------------------------
a = parse(["--gate-map-preset", "gpn"])
kw = map_kwargs(a)
want = dict(near_field_m=2.0, point="mid", capture_epochs=True, oosm_s=0.15, partial=True, alias_consider=True, stack_kind_assoc=True,
            partial_map_sigma=0.055, map_sigma_hv=MEAS, partial_corr_tau_s=0.454, partial_corr_eta=0.25, **LX)
chk(kw == want, "preset gpn: start_map's keyword arguments", kw)
n = map_noise(a)
chk(n.map_hv == MEAS and (n.r_floor, n.t_floor) == tuple(map_fusion.FLOORS_MEASURED) and n.row_cov
    and n.bearing_t_floor == map_fusion.Noise().t_floor and not n.pose_cov,
    "preset gpn: the Noise has the measured map term, the measured floors (bearings the fixed floor) and the row covariance",
    vars(n))
a = parse(["--gate-map-preset", "gpn", "--gate-map-point", "as_is", "--gate-map-near-field-m", "0", "--no-gate-map-row-cov",
           "--no-gate-map-capture-epochs"])
chk("point" not in map_kwargs(a) and "near_field_m" not in map_kwargs(a) and "capture_epochs" not in map_kwargs(a)
    and "oosm_s" not in map_kwargs(a) and not map_noise(a).row_cov and map_kwargs(a).get("partial"),
    "preset gpn: an option typed explicitly still wins", map_kwargs(a))
a = parse(["--gate-map-preset", "gpn", "--no-gate-map-partial"])
chk(not a.gate_map_partial and not a.gate_map_alias_consider and not a.gate_map_stack_kind_assoc
    and not any(k.startswith("partial") or k in ("alias_consider", "stack_kind_assoc", "map_sigma_hv") for k in map_kwargs(a))
    and map_kwargs(a).get("point") == "mid",
    "preset gpn --no-gate-map-partial: the partial rows and their switches off, the rest of the preset on", map_kwargs(a))

# ---- 3. the single options ----------------------------------------------------------------------------------------------
a = parse(["--gate-map-point", "mid", "--gate-map-file", "cam", "--gate-map-partial", "--gate-map-sigma-hv", "measured",
           "--gate-map-main-sigma-hv", "0.05,0.03"])
chk(a.gate_map_point == "mid" and a.gate_map_file == "cam", "--gate-map-point mid / --gate-map-file cam parse")
chk(a.gate_map_sigma_hv_v == MEAS and a.gate_map_main_sigma_hv_v == (0.05, 0.03),
    "--gate-map-sigma-hv measured and an explicit H,V parse", f"{a.gate_map_sigma_hv_v} {a.gate_map_main_sigma_hv_v}")
n = map_noise(a)
chk(n.map_hv == (0.05, 0.03) and n.map_sigma == map_fusion.Noise().map_sigma, "--gate-map-main-sigma-hv reaches map_fusion.Noise.map_hv")
chk(parse(["--gate-map-partial"]).gate_map_sigma_hv_v == MEAS, "--gate-map-partial: the partial map term is the measured (h, v)")
chk(parse(["--gate-map-partial", "--gate-map-sigma-hv", "off"]).gate_map_sigma_hv_v is None, "--gate-map-sigma-hv off: the isotropic partial term")
chk(map_noise(parse(["--gate-map-floors", "method"])).floors_by_method == map_fusion.FLOORS_BY_METHOD, "--gate-map-floors method")
chk(map_noise(parse(["--gate-map-v3-floors", "measured"])).floors_by_prefix is not None, "--gate-map-v3-floors measured")
cam = map_fusion.load_map("cam")
chk(len(cam) == 11 and any(abs(x["p"] - y["p"]).max() > 0.01 for x, y in zip(cam, sv)), "the file names load two different 11-opening maps")

# ---- 4. the fusion start_map builds (StartSequence.start_map's constructor call, without a flight) ------------------------
import start_sequence                                      # noqa: E402


def _built(extra):
    a = parse(extra)

    class _Log:
        def event(self, *k, **kw):
            pass

        def pub(self, *k, **kw):
            pass
    s = start_sequence.StartSequence.__new__(start_sequence.StartSequence)
    s.a, s.log, s.camera = a, _Log(), None
    s.gate_source = None
    try:
        s.start_map(0.0)
    except SystemExit:
        raise
    except Exception:                                      # the glue past the constructor needs a flight; the fusion is built first
        pass
    return getattr(s, "mapfuse", None)


def _check_builds(est):
    """start_map's fusion under one --native-est (the C++ filter class is chosen once per process: off first, then on)."""
    cls = "NativeMapFusion" if est == "on" else "MapFusion"
    for extra, want in ((["--gate-map-file", "survey"], ("as_is", None, "survey", False, False)),
                        (["--gate-map-preset", "gpn"], ("mid", MEAS, "survey", True, True)),
                        (["--gate-map-partial", "--gate-map-file", "cam"], ("as_is", MEAS, "cam", True, False))):
        m = _built(["--native-est", est] + extra)
        if m is None:
            chk(False, "--native-est %s %s: start_map builds the fusion" % (est, " ".join(extra)))
            continue
        ref = map_fusion.load_map(want[2])
        chk(type(m).__name__ == cls and m.point == want[0] and m.map_sigma_hv == want[1] and m.partial == want[3]
            and m.capture_epochs == want[4] and all((g["p"] == r["p"]).all() for g, r in zip(m.gates, ref)),
            "--native-est %s %s: a %s, point %s, partial map sigma %s, the %s map, partial %s, capture epochs %s"
            % ((est, " ".join(extra), cls) + want), f"{type(m).__name__} {m.point} {m.map_sigma_hv} {m.partial} {m.capture_epochs}")
    for extra, want in ((["--gate-map-partial"], sa.PARTIAL_CORR_MAP_DEFAULT),
                        (["--gate-map-partial", "--gate-map-partial-corr-map", "iso"], "iso"),
                        (["--gate-map-partial", "--gate-map-partial-corr-map", "white"], "white"),
                        (["--gate-map-partial", "--gate-map-partial-corr-map", "bias"], "bias"),
                        (["--gate-map-partial", "--gate-map-partial-corr", "off"], "iso")):
        m = _built(["--native-est", est] + extra)
        chk(m is not None and m.partial_corr_map == want, "--native-est %s %s: partial_corr_map %s" % (est, " ".join(extra), want),
            None if m is None else m.partial_corr_map)


_check_builds("off")
_check_builds("on")

# ---- 5. the refusals (with --native-est on: the filter class chosen above) -------------------------------------------------
for extra in (["--gate-map-partial", "--gate-map-partial-corr", "off", "--gate-map-partial-corr-map", "bias"],
              ["--gate-map-partial-corr-map", "white"]):
    try:
        _built(extra + ["--native-est", "on"])
        chk(False, "refused: %s" % " ".join(extra))
    except SystemExit:
        chk(True, "refused: %s (the map term's placement needs the bias states)" % " ".join(extra))
refused(["--gate-map-sigma-hv", "measured"], "a typed --gate-map-sigma-hv without --gate-map-partial")
refused(["--gate-map-alias-consider"], "a partial-row switch without --gate-map-partial")
refused(["--gate-map-main-sigma-hv", "0.04"], "a one-number H,V")
refused(["--gate-map-main-sigma-hv", "0.04,-1"], "a negative sigma")
refused(["--gate-map-file", "/nonexistent/map.json"], "a map file that does not load")
refused(["--gate-map-point", "face"], "an unknown point convention")
refused(["--gate-map-states"], "--gate-map-states without the measured map term")
refused(["--gate-map-partial", "--gate-map-view-corr", "--gate-map-tau-c", "1"], "--gate-map-partial with --gate-map-view-corr")
refused(["--gate-map-bearing-floor", "measured"], "--gate-map-bearing-floor without --gate-map-floors measured")
refused(["--gate-map-near-field-m", "-1"], "a negative near field")

# ---- 6. the ROS bundle (tools/ros2/bundle.py -> estimator_node): the same switches, each key only when on -------------------
sys.path.insert(0, os.path.join(REPO, "tools", "ros2"))
import bundle                                             # noqa: E402
NEW_NOISE = ("map_hv", "bearing_t_floor", "floors_by_method", "floors_by_prefix", "row_cov")
NEW_SET = ("near_field_m", "point", "map_states", "capture_epochs", "oosm_s", "partial", "alias_consider", "stack_kind_assoc",
           "partial_map_sigma", "stack_margin", "partial_tau_s", "partial_corr_tau_s", "partial_corr_eta", "partial_corr_consider",
           "map_sigma_hv", "partial_corr_map")
e = bundle.make(BASE + ["--native-est", "on"])["est"]
chk(not any(k in e["noise"] for k in NEW_NOISE) and not any(k in e["settings"] for k in NEW_SET),
    "bundle, default: no GPN key in est.noise / est.settings (the bundle as before)")
e = bundle.make(BASE + ["--native-est", "on", "--gate-map-preset", "gpn"])["est"]
n = map_noise(parse(["--native-est", "on", "--gate-map-preset", "gpn"]))
chk(e["noise"]["map_hv"] == list(MEAS) and e["noise"]["row_cov"] is True and e["noise"]["bearing_t_floor"] == 0.2
    and (e["noise"]["r_floor"], e["noise"]["t_floor"]) == (n.r_floor, n.t_floor),
    "bundle, preset gpn: est.noise carries the measured map term, floors, bearing floor and row covariance", e["noise"])
want = dict(near_field_m=2.0, point="mid", capture_epochs=True, oosm_s=0.15, partial=True, alias_consider=True,
            stack_kind_assoc=True, partial_map_sigma=0.055, map_sigma_hv=list(MEAS), partial_corr_tau_s=0.454, partial_corr_eta=0.25)
chk(all(e["settings"].get(k) == v for k, v in want.items()), "bundle, preset gpn: est.settings carries start_map's keyword arguments",
    {k: e["settings"].get(k) for k in want})

print("ALL PASS" if not FAILS else "%d FAILED: %s" % (len(FAILS), FAILS))
sys.exit(1 if FAILS else 0)
